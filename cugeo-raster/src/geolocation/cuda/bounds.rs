// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::layout::{arena_bytes, BoundsCell, BoundsResult};
use crate::cuda::{
    check, current_context, ranges_overlap, synchronize, ContextIdentity, CudaEvent,
};
use crate::layout_cuda::validate_device_span;
use crate::raster::validate_element_layout;
use crate::{Error, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::mem::size_of;

extern "C" {
    fn cugeo_raster_geolocation_bounds_launch(
        cells: *const BoundsCell,
        results: *mut BoundsResult,
        count: usize,
        workers: usize,
        arena: *mut u8,
        capacity: u32,
        stream: usize,
    ) -> c_int;
}
pub(super) struct Batch<'a> {
    pub cells: *const BoundsCell,
    pub cells_bytes: usize,
    pub results: *mut BoundsResult,
    pub results_bytes: usize,
    pub arena: *mut u8,
    pub arena_bytes: usize,
    pub count: usize,
    pub workers: usize,
    pub capacity: u32,
    pub borrow: PhantomData<&'a mut [u8]>,
}
impl Batch<'_> {
    pub(super) fn validate(&self) -> Result<()> {
        if self.count == 0
            || self.workers == 0
            || self.workers > self.count
            || self.workers > (i32::MAX as usize) * 64
            || !(1..=26).contains(&self.capacity)
        {
            return Err(Error::InvalidArgument(
                "invalid geolocation batch shape/capacity".into(),
            ));
        }
        let spans = [
            (
                self.cells as usize,
                self.cells_bytes,
                size_of::<BoundsCell>(),
            ),
            (
                self.results as usize,
                self.results_bytes,
                size_of::<BoundsResult>(),
            ),
        ];
        for (pointer, extent, stride) in spans {
            if pointer % 16 != 0 {
                return Err(Error::Buffer("geolocation wire is misaligned".into()));
            }
            validate_element_layout(
                pointer,
                extent,
                self.count,
                1,
                stride / 8,
                stride,
                stride,
                8,
                8,
            )?;
        }
        let needed = arena_bytes(self.workers)?;
        if self.arena.is_null() || self.arena as usize % 16 != 0 || self.arena_bytes < needed {
            return Err(Error::Buffer(
                "geolocation caller arena is short or misaligned".into(),
            ));
        }
        let regions = [
            (self.cells as usize, self.cells_bytes),
            (self.results as usize, self.results_bytes),
            (self.arena as usize, self.arena_bytes),
        ];
        for (i, &(a, n)) in regions.iter().enumerate() {
            for &(b, m) in &regions[..i] {
                if ranges_overlap(a as *const u8, n, b as *const u8, m)? {
                    return Err(Error::Buffer("geolocation buffer alias".into()));
                }
            }
        }
        Ok(())
    }
}
pub(super) struct Completion<'a> {
    event: CudaEvent,
    _batch: Batch<'a>,
}
impl Completion<'_> {
    pub(super) fn query(&mut self) -> Result<bool> {
        self.event.query("query geolocation bounds")
    }
    pub(super) fn wait(&mut self) -> Result<()> {
        self.event.wait("wait geolocation bounds")
    }
}
/// Enqueues a checked batch on the caller's explicit CUDA stream.
///
/// # Safety
///
/// The identified context must stay alive until the completion drops. The stream
/// must belong to that context and stay alive through submission. Cell storage
/// must stay addressable and immutable, and result/arena storage addressable and
/// exclusive to this operation, until the completion drops. Producers must be
/// ordered before this operation on the stream. The lifetime marker retains no
/// foreign allocation, context or stream owner.
pub(super) unsafe fn enqueue_bounds_batch(
    batch: Batch<'_>,
    identity: ContextIdentity,
    stream: usize,
) -> Result<Completion<'_>> {
    identity.validate()?;
    crate::cuda::require_current_stream(stream)?;
    batch.validate()?;
    let context = current_context()?;
    for (p, n) in [
        (batch.cells.cast::<u8>(), batch.cells_bytes),
        (batch.results.cast(), batch.results_bytes),
        (batch.arena.cast_const(), batch.arena_bytes),
    ] {
        validate_device_span(p, n, context, "geolocation bounds")?;
    }
    let mut event = CudaEvent::create(context, "create geolocation bounds event")?;
    let submitted = check(
        unsafe {
            cugeo_raster_geolocation_bounds_launch(
                batch.cells,
                batch.results,
                batch.count,
                batch.workers,
                batch.arena,
                batch.capacity,
                stream,
            )
        },
        "launch geolocation bounds",
    )
    .and_then(|()| event.record(stream, "record geolocation bounds"));
    if let Err(error) = submitted {
        if unsafe { synchronize(stream as *mut c_void) } != 0 {
            std::process::abort();
        }
        return Err(error);
    }
    Ok(Completion {
        event,
        _batch: batch,
    })
}
