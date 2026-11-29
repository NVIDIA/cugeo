// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{abi, call, CError};
use super::descriptors::{byte_span, spans_overlap, CBuffer, CStatus};
use crate::{Buffer, BufferMut, Error, Result, RowStatus};

#[repr(C)]
pub struct ConvergenceIo {
    pub abi_size: u32,
    pub reserved: u32,
    pub longitude: CBuffer,
    pub latitude: CBuffer,
    pub convergence: CBuffer,
    pub status: CStatus,
}
unsafe fn record<'a>(io: *const ConvergenceIo) -> Result<&'a ConvergenceIo> {
    if io.is_null() || (io as usize) % std::mem::align_of::<ConvergenceIo>() != 0 {
        return Err(Error::InvalidArgument(
            "convergence IO is null or misaligned".into(),
        ));
    }
    let size = unsafe { io.cast::<u32>().read() };
    abi(size, std::mem::size_of::<ConvergenceIo>(), "convergence IO")?;
    Ok(unsafe { &*io })
}
unsafe fn validate(io: *const ConvergenceIo) -> Result<usize> {
    let io = unsafe { record(io) }?;
    if io.reserved != 0 {
        return Err(Error::InvalidArgument(
            "convergence IO reserved field must be zero".into(),
        ));
    }
    let count = io.longitude.count;
    let mut spans = [None; 3];
    for (index, b) in [&io.longitude, &io.latitude, &io.convergence]
        .into_iter()
        .enumerate()
    {
        abi(
            b.abi_size,
            std::mem::size_of::<CBuffer>(),
            "convergence buffer",
        )?;
        if b.reserved != 0 || b.count != count {
            return Err(Error::InvalidArgument(
                "convergence buffer metadata mismatch".into(),
            ));
        }
        unsafe {
            Buffer::from_raw(
                b.data.cast(),
                b.extent_bytes,
                b.offset_bytes,
                b.stride_bytes,
                count,
            )?;
        }
        spans[index] = byte_span(b.data as usize, b.offset_bytes, b.stride_bytes, 8, count)?;
    }
    abi(
        io.status.abi_size,
        std::mem::size_of::<CStatus>(),
        "convergence status",
    )?;
    let status = &io.status;
    if status.reserved != 0 || status.count != count {
        return Err(Error::InvalidArgument(
            "convergence status metadata mismatch".into(),
        ));
    }
    crate::buffer::validate(
        status.data as usize,
        status.extent_bytes,
        status.offset_bytes,
        status.stride_bytes,
        count,
        1,
        1,
    )?;
    let status_span = byte_span(
        status.data as usize,
        status.offset_bytes,
        status.stride_bytes,
        1,
        count,
    )?;
    if spans_overlap(spans[0], spans[2])
        || spans_overlap(spans[1], spans[2])
        || spans.iter().any(|s| spans_overlap(*s, status_span))
    {
        return Err(Error::Buffer(
            "convergence outputs overlap another buffer".into(),
        ));
    }
    let control = byte_span(
        io as *const _ as usize,
        0,
        1,
        std::mem::size_of::<ConvergenceIo>(),
        1,
    )?;
    if spans.iter().any(|s| spans_overlap(*s, control)) || spans_overlap(status_span, control) {
        return Err(Error::Buffer(
            "convergence data overlaps its descriptors".into(),
        ));
    }
    Ok(count)
}
fn controls_alias(io: *const ConvergenceIo, error: *const CError) -> bool {
    if error.is_null() || io.is_null() {
        return false;
    }
    let span = |base, offset, stride, width, count| byte_span(base, offset, stride, width, count);
    let e = span(error as usize, 0, 1, std::mem::size_of::<CError>(), 1)
        .ok()
        .flatten();
    let size = unsafe { io.cast::<u32>().read_unaligned() } as usize;
    let width = size.clamp(
        std::mem::size_of::<u32>(),
        std::mem::size_of::<ConvergenceIo>(),
    );
    if spans_overlap(e, span(io as usize, 0, 1, width, 1).ok().flatten()) {
        return true;
    }
    let Ok(io) = (unsafe { record(io) }) else {
        return false;
    };
    for b in [&io.longitude, &io.latitude, &io.convergence] {
        if let Ok(s) = span(b.data as usize, b.offset_bytes, b.stride_bytes, 8, b.count) {
            if spans_overlap(e, s) {
                return true;
            }
        }
    }
    match span(
        io.status.data as usize,
        io.status.offset_bytes,
        io.status.stride_bytes,
        1,
        io.status.count,
    ) {
        Ok(s) => spans_overlap(e, s),
        Err(_) => false,
    }
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_utm_convergence_host(
    zone: u32,
    south: u32,
    io: *const ConvergenceIo,
    error: *mut CError,
) -> u32 {
    if controls_alias(io, error) {
        return 1;
    }
    call(error, || {
        unsafe { record(io) }?;
        if !(1..=60).contains(&zone) || south > 1 {
            return Err(Error::InvalidArgument(
                "convergence needs zone 1..60 and south=0/1".into(),
            ));
        }
        let count = unsafe { validate(io) }?;
        crate::UtmProfile::current()?;
        let io = unsafe { &*io };
        let read = |b: &CBuffer| unsafe {
            Buffer::from_raw(
                b.data.cast(),
                b.extent_bytes,
                b.offset_bytes,
                b.stride_bytes,
                count,
            )
        };
        let lon = read(&io.longitude)?;
        let lat = read(&io.latitude)?;
        let mut out = unsafe {
            BufferMut::from_raw(
                io.convergence.data.cast(),
                io.convergence.extent_bytes,
                io.convergence.offset_bytes,
                io.convergence.stride_bytes,
                count,
            )
        }?;
        for i in 0..count {
            let x = unsafe { lon.get(i) };
            let y = unsafe { lat.get(i) };
            let value = crate::utm_convergence(x, y, zone as u8, south != 0)?;
            let status = if !x.is_finite() || !y.is_finite() {
                RowStatus::InvalidInput
            } else if value.is_some() {
                RowStatus::Ok
            } else {
                RowStatus::OutOfDomain
            };
            unsafe {
                out.set(i, value.unwrap_or(f64::NAN));
                *io.status
                    .data
                    .add(io.status.offset_bytes + i * io.status.stride_bytes) = status as u8;
            }
        }
        Ok(())
    })
}
#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cugeo_proj_convergence_launch(
        io: *const ConvergenceIo,
        zone: u32,
        south: u32,
        arithmetic: u32,
        context: usize,
        stream: usize,
        message: *mut std::ffi::c_char,
        capacity: usize,
    ) -> i32;
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_utm_convergence_enqueue(
    prepared: *const super::projection::Prepared,
    io: *const ConvergenceIo,
    stream: usize,
    error: *mut CError,
) -> u32 {
    if controls_alias(io, error) {
        return 1;
    }
    call(error, || {
        unsafe { validate(io) }?;
        if stream <= 2 {
            return Err(Error::InvalidArgument(
                "convergence requires current context and nondefault stream".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let (parameters, context) = prepared
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("prepared is null".into()))?
                .convergence()?;
            crate::cuda::validate_context(context)?;
            crate::cuda::invoke(|message, capacity| unsafe {
                cugeo_proj_convergence_launch(
                    io,
                    u32::from(parameters.zone),
                    u32::from(parameters.south),
                    parameters.arithmetic as u32,
                    context,
                    stream,
                    message,
                    capacity,
                )
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = prepared;
            Err(Error::CudaUnavailable("convergence requires cuda".into()))
        }
    })
}
