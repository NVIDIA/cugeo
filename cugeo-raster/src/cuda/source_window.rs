// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    check, cuda_copy_async, current_context, require_device_span, require_stream, synchronize,
    SourcePixelMap,
};
use crate::window::{PixelWindow, RasterExtent};
use crate::Interpolation;
use crate::{Error, Result};
use std::ffi::{c_int, c_void};
use std::ptr;

extern "C" {
    fn cugeo_raster_cuda_source_window_impl(
        x: *const f64,
        y: *const f64,
        status: *const u8,
        count: usize,
        width: usize,
        height: usize,
        interpolation: u32,
        scratch: *mut c_void,
        bytes: *mut usize,
        result: *mut c_void,
        stream: usize,
    ) -> c_int;
}

pub(crate) fn scratch_bytes(count: usize) -> Result<usize> {
    let mut bytes = 0;
    check(
        unsafe {
            cugeo_raster_cuda_source_window_impl(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                count,
                1,
                1,
                1,
                ptr::null_mut(),
                &mut bytes,
                ptr::null_mut(),
                0,
            )
        },
        "query source-window reduction storage",
    )?;
    bytes
        .checked_add(256)
        .ok_or_else(|| Error::ResourceLimit("source-window scratch overflow".into()))
}

pub(crate) unsafe fn reduce(
    map: &SourcePixelMap,
    count: usize,
    source: RasterExtent,
    interpolation: Interpolation,
    scratch: *mut c_void,
    bytes: usize,
    stream: usize,
) -> Result<Option<PixelWindow>> {
    let context = current_context()?;
    let required = scratch_bytes(count)?;
    if bytes < required
        || (scratch as usize) % 256 != 0
        || map.x_extent
            != count
                .checked_mul(8)
                .ok_or_else(|| Error::Buffer("map extent overflow".into()))?
        || map.y_extent != map.x_extent
        || map.status_extent < count
    {
        return Err(Error::Buffer(
            "source-window reduction extents disagree".into(),
        ));
    }
    require_stream(context, stream)?;
    for (pointer, length) in [
        (scratch as usize, required),
        (map.x as usize, map.x_extent),
        (map.y as usize, map.y_extent),
        (map.status as usize, count),
    ] {
        require_device_span(context, pointer, length)?;
    }
    let mut temporary = bytes - 256;
    check(
        cugeo_raster_cuda_source_window_impl(
            map.x,
            map.y,
            map.status,
            count,
            source.width,
            source.height,
            interpolation as u32,
            scratch.cast::<u8>().add(256).cast(),
            &mut temporary,
            scratch,
            stream,
        ),
        "reduce status-qualified source window",
    )?;
    let mut bounds = [0usize; 4];
    let copy = cuda_copy_async(
        bounds.as_mut_ptr().cast(),
        scratch,
        std::mem::size_of_val(&bounds),
        2,
        stream,
        "read source-window control summary",
    );
    if synchronize(stream as *mut c_void) != 0 {
        std::process::abort();
    }
    copy?;
    if bounds[2] == 0 && bounds[3] == 0 {
        return Ok(None);
    }
    let width = bounds[2]
        .checked_sub(bounds[0])
        .ok_or_else(|| Error::Internal("source-window reduction has inverted bounds".into()))?;
    let height = bounds[3]
        .checked_sub(bounds[1])
        .ok_or_else(|| Error::Internal("source-window reduction has inverted bounds".into()))?;
    let window = PixelWindow::new(bounds[0], bounds[1], width, height)?;
    if !window.is_within(source) {
        return Err(Error::Internal(
            "source-window reduction exceeds source".into(),
        ));
    }
    Ok(Some(window))
}
