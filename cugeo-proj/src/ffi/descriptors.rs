// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::abi;
use crate::buffer::{may_overlap, same_layout, validate, validate_bitmap};
use crate::{Error, Result};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CBuffer {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) offset_bytes: usize,
    pub(super) stride_bytes: usize,
    pub(super) count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CBitmap {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) data: *mut u8,
    pub(super) extent_bytes: usize,
    pub(super) bit_offset: usize,
    pub(super) count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CStatus {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) data: *mut u8,
    pub(super) extent_bytes: usize,
    pub(super) offset_bytes: usize,
    pub(super) stride_bytes: usize,
    pub(super) count: usize,
}

#[repr(C)]
pub struct CTransformIo {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) x: CBuffer,
    pub(super) y: CBuffer,
    pub(super) out_x: CBuffer,
    pub(super) out_y: CBuffer,
    pub(super) input_validity: *const CBitmap,
    pub(super) output_validity: *mut CBitmap,
    pub(super) status: CStatus,
    pub(super) failure_causes: *mut CStatus,
}

#[repr(C)]
pub struct CTransformIo3d {
    pub(super) abi_size: u32,
    pub(super) reserved: u32,
    pub(super) x: CBuffer,
    pub(super) y: CBuffer,
    pub(super) z: CBuffer,
    pub(super) out_x: CBuffer,
    pub(super) out_y: CBuffer,
    pub(super) out_z: CBuffer,
    pub(super) input_validity: *const CBitmap,
    pub(super) output_validity: *mut CBitmap,
    pub(super) status: CStatus,
    pub(super) failure_causes: *mut CStatus,
}

fn is_zeroed(buffer: &CBuffer) -> bool {
    buffer.abi_size == 0
        && buffer.reserved == 0
        && buffer.data.is_null()
        && buffer.extent_bytes == 0
        && buffer.offset_bytes == 0
        && buffer.stride_bytes == 0
        && buffer.count == 0
}

/// Validate a descriptor for rows of `dimensions` ordinates. Rows of two
/// ordinates take no height: `z` and `out_z` must be zero-initialized.
pub(super) unsafe fn validate_io_3d(io: &CTransformIo3d, dimensions: usize) -> Result<usize> {
    abi(io.abi_size, std::mem::size_of::<CTransformIo3d>(), "io")?;
    if io.reserved != 0 {
        return Err(Error::InvalidArgument("io.reserved must be zero".into()));
    }
    match dimensions {
        3 => {}
        2 if is_zeroed(&io.z) && is_zeroed(&io.out_z) => {}
        2 => {
            return Err(Error::InvalidArgument(
                "a two-dimensional pair takes no height; z and out_z must be zero-initialized"
                    .into(),
            ))
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "rows of {other} ordinates are not supported"
            )))
        }
    }
    let inputs = [("x", &io.x), ("y", &io.y), ("z", &io.z)];
    let outputs = [
        ("out_x", &io.out_x),
        ("out_y", &io.out_y),
        ("out_z", &io.out_z),
    ];
    let count = io.x.count;
    for &(name, buffer) in inputs[..dimensions].iter().chain(&outputs[..dimensions]) {
        abi(buffer.abi_size, std::mem::size_of::<CBuffer>(), name)?;
        if buffer.reserved != 0 {
            return Err(Error::InvalidArgument(format!(
                "{name}.reserved must be zero"
            )));
        }
        if buffer.count != count {
            return Err(Error::InvalidArgument("all IO counts must match".into()));
        }
        validate(
            buffer.data as usize,
            buffer.extent_bytes,
            buffer.offset_bytes,
            buffer.stride_bytes,
            count,
            8,
            8,
        )?;
    }
    abi(io.status.abi_size, std::mem::size_of::<CStatus>(), "status")?;
    if io.status.reserved != 0 || io.status.count != count {
        return Err(Error::InvalidArgument("status metadata mismatch".into()));
    }
    validate(
        io.status.data as usize,
        io.status.extent_bytes,
        io.status.offset_bytes,
        io.status.stride_bytes,
        count,
        1,
        1,
    )?;
    for (name, bitmap) in [
        ("input_validity", io.input_validity),
        ("output_validity", io.output_validity.cast_const()),
    ] {
        if let Some(bitmap) = bitmap.as_ref() {
            abi(bitmap.abi_size, std::mem::size_of::<CBitmap>(), name)?;
            if bitmap.reserved != 0 || bitmap.count != count {
                return Err(Error::InvalidArgument(format!("{name} metadata mismatch")));
            }
        }
    }
    let span = |(_, buffer): (&str, &CBuffer)| {
        (
            buffer.data as usize,
            buffer.offset_bytes,
            buffer.stride_bytes,
        )
    };
    let (inputs, outputs) = (inputs.map(span), outputs.map(span));
    let (inputs, outputs) = (&inputs[..dimensions], &outputs[..dimensions]);
    for (index, output) in outputs.iter().enumerate() {
        for other in &outputs[index + 1..] {
            if may_overlap(
                output.0, output.1, output.2, other.0, other.1, other.2, count,
            ) {
                return Err(Error::Buffer("output buffers overlap".into()));
            }
        }
        for (input_index, input) in inputs.iter().enumerate() {
            let exact = input_index == index
                && same_layout(input.0, input.1, input.2, output.0, output.1, output.2);
            if !exact
                && may_overlap(
                    input.0, input.1, input.2, output.0, output.1, output.2, count,
                )
            {
                return Err(Error::Buffer(
                    "an output partially overlaps an input; only exact in-place ordinates are accepted"
                        .into(),
                ));
            }
        }
    }
    Ok(count)
}

/// Validate the optional failure-cause buffer and the output bitmaps of a 3D
/// descriptor, and reject overlaps between the status, cause, validity, and
/// coordinate outputs.
pub(super) unsafe fn validate_io_3d_outputs(
    io: &CTransformIo3d,
    count: usize,
    dimensions: usize,
) -> Result<()> {
    let causes = io.failure_causes.as_ref();
    for (name, bitmap) in [
        ("input_validity", io.input_validity),
        ("output_validity", io.output_validity.cast_const()),
    ] {
        if let Some(bitmap) = bitmap.as_ref() {
            if count > 0 && bitmap.data.is_null() {
                return Err(Error::Buffer(format!("null {name} data")));
            }
            validate_bitmap(bitmap.extent_bytes, bitmap.bit_offset, count)?;
            validate_bitmap_address(bitmap.data as usize, bitmap.bit_offset, count)?;
        }
    }
    if let Some(causes) = causes {
        validate_failure_causes(causes, count)?;
    }
    let outputs = [
        byte_span(
            io.status.data as usize,
            io.status.offset_bytes,
            io.status.stride_bytes,
            1,
            count,
        )?,
        match io.output_validity.as_ref() {
            Some(bitmap) => bitmap_span(bitmap.data as usize, bitmap.bit_offset, count)?,
            None => None,
        },
        match causes {
            Some(causes) => byte_span(
                causes.data as usize,
                causes.offset_bytes,
                causes.stride_bytes,
                1,
                count,
            )?,
            None => None,
        },
    ];
    let mut coordinates = [None; 3];
    for (span, buffer) in coordinates
        .iter_mut()
        .zip([&io.out_x, &io.out_y, &io.out_z])
        .take(dimensions)
    {
        *span = byte_span(
            buffer.data as usize,
            buffer.offset_bytes,
            buffer.stride_bytes,
            8,
            count,
        )?;
    }
    for (index, span) in outputs.iter().enumerate() {
        if outputs[index + 1..]
            .iter()
            .chain(&coordinates[..dimensions])
            .any(|other| spans_overlap(*span, *other))
        {
            return Err(Error::Buffer(
                "status, failure causes, output validity, and coordinate outputs must not overlap"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Validate the size tag, metadata, and byte range of an optional
/// failure-cause buffer, which holds one `cugeo_proj_row_failure` byte per row.
unsafe fn validate_failure_causes(causes: &CStatus, count: usize) -> Result<()> {
    abi(
        causes.abi_size,
        std::mem::size_of::<CStatus>(),
        "failure_causes",
    )?;
    if causes.reserved != 0 || causes.count != count {
        return Err(Error::InvalidArgument(
            "failure_causes metadata mismatch".into(),
        ));
    }
    validate(
        causes.data as usize,
        causes.extent_bytes,
        causes.offset_bytes,
        causes.stride_bytes,
        count,
        1,
        1,
    )
}

/// Call `body` with one `cugeo_proj_row_failure` byte per row of a validated
/// cause buffer, or with `None` when the buffer is absent. A one-byte stride
/// lends `body` the caller's bytes; any other stride lends a temporary that is
/// scattered to the buffer after `body` succeeds.
pub(super) unsafe fn with_failure_causes(
    causes: Option<&CStatus>,
    count: usize,
    body: impl FnOnce(Option<&mut [u8]>) -> Result<()>,
) -> Result<()> {
    let Some(causes) = causes else {
        return body(None);
    };
    if count == 0 {
        return body(Some(&mut []));
    }
    let base = causes.data.add(causes.offset_bytes);
    if causes.stride_bytes == 1 {
        return body(Some(std::slice::from_raw_parts_mut(base, count)));
    }
    let mut bytes = crate::proj::crs::preparation::vector(count)?;
    bytes.resize(count, 0_u8);
    body(Some(&mut bytes))?;
    for (row, byte) in bytes.into_iter().enumerate() {
        *base.add(row * causes.stride_bytes) = byte;
    }
    Ok(())
}

pub(crate) struct ValidatedIo<'a> {
    pub(crate) raw: *const CTransformIo,
    pub(super) count: usize,
    pub(super) _lifetime: std::marker::PhantomData<&'a CTransformIo>,
}
pub(super) unsafe fn validate_io<'a>(io: *const CTransformIo) -> Result<ValidatedIo<'a>> {
    let io = io
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("transform IO is null".into()))?;
    abi(io.abi_size, std::mem::size_of::<CTransformIo>(), "io")?;
    for (name, b) in [
        ("x", &io.x),
        ("y", &io.y),
        ("out_x", &io.out_x),
        ("out_y", &io.out_y),
    ] {
        abi(b.abi_size, std::mem::size_of::<CBuffer>(), name)?;
        if b.reserved != 0 {
            return Err(Error::InvalidArgument(format!(
                "{name}.reserved must be zero"
            )));
        }
    }
    let count = io.x.count;
    if [io.y.count, io.out_x.count, io.out_y.count, io.status.count]
        .iter()
        .any(|&n| n != count)
    {
        return Err(Error::InvalidArgument("all IO counts must match".into()));
    }
    abi(io.status.abi_size, std::mem::size_of::<CStatus>(), "status")?;
    if io.status.reserved != 0 {
        return Err(Error::InvalidArgument(
            "status.reserved must be zero".into(),
        ));
    }
    validate(
        io.status.data as usize,
        io.status.extent_bytes,
        io.status.offset_bytes,
        io.status.stride_bytes,
        count,
        1,
        1,
    )?;
    for b in [&io.x, &io.y, &io.out_x, &io.out_y] {
        validate(
            b.data as usize,
            b.extent_bytes,
            b.offset_bytes,
            b.stride_bytes,
            count,
            8,
            8,
        )?;
    }
    if let Some(v) = io.input_validity.as_ref() {
        abi(v.abi_size, std::mem::size_of::<CBitmap>(), "input_validity")?;
        if v.reserved != 0 || v.count != count {
            return Err(Error::InvalidArgument(
                "input validity metadata mismatch".into(),
            ));
        }
        if count > 0 && v.data.is_null() {
            return Err(Error::Buffer("null input validity data".into()));
        }
        validate_bitmap(v.extent_bytes, v.bit_offset, count)?;
        validate_bitmap_address(v.data as usize, v.bit_offset, count)?;
    }
    if let Some(v) = io.output_validity.as_mut() {
        abi(
            v.abi_size,
            std::mem::size_of::<CBitmap>(),
            "output_validity",
        )?;
        if v.reserved != 0 || v.count != count {
            return Err(Error::InvalidArgument(
                "output validity metadata mismatch".into(),
            ));
        }
        if count > 0 && v.data.is_null() {
            return Err(Error::Buffer("null output validity data".into()));
        }
        validate_bitmap(v.extent_bytes, v.bit_offset, count)?;
        validate_bitmap_address(v.data as usize, v.bit_offset, count)?;
    }
    if let Some(causes) = io.failure_causes.as_ref() {
        validate_failure_causes(causes, count)?;
    }
    validate_overlap(io, count)?;
    Ok(ValidatedIo {
        raw: io,
        count,
        _lifetime: std::marker::PhantomData,
    })
}
unsafe fn validate_overlap(io: &CTransformIo, count: usize) -> Result<()> {
    let same_x = same_layout(
        io.x.data as usize,
        io.x.offset_bytes,
        io.x.stride_bytes,
        io.out_x.data as usize,
        io.out_x.offset_bytes,
        io.out_x.stride_bytes,
    );
    let same_y = same_layout(
        io.y.data as usize,
        io.y.offset_bytes,
        io.y.stride_bytes,
        io.out_y.data as usize,
        io.out_y.offset_bytes,
        io.out_y.stride_bytes,
    );
    for (name, a, b) in [
        ("output x/output y", &io.out_x, &io.out_y),
        ("input x/output y", &io.x, &io.out_y),
        ("input y/output x", &io.y, &io.out_x),
    ] {
        if may_overlap(
            a.data as usize,
            a.offset_bytes,
            a.stride_bytes,
            b.data as usize,
            b.offset_bytes,
            b.stride_bytes,
            count,
        ) {
            return Err(Error::Buffer(format!("ambiguous partial overlap: {name}")));
        }
    }
    for (name, a, b, exact) in [
        ("input x/output x", &io.x, &io.out_x, same_x),
        ("input y/output y", &io.y, &io.out_y, same_y),
    ] {
        if !exact
            && may_overlap(
                a.data as usize,
                a.offset_bytes,
                a.stride_bytes,
                b.data as usize,
                b.offset_bytes,
                b.stride_bytes,
                count,
            )
        {
            return Err(Error::Buffer(format!("ambiguous partial overlap: {name}")));
        }
    }
    if same_x != same_y {
        return Err(Error::Buffer(
            "in-place execution requires both ordinates to be exactly in place".into(),
        ));
    }

    // Status and validity are written asynchronously by both host and CUDA
    // paths. They may not alias ordinates, and distinct validity descriptors
    // may not overlap one another. Exact input/output validity aliasing is
    // allowed so callers can update an existing bitmap in place.
    let numeric_spans = [
        (
            "input x",
            byte_span(
                io.x.data as usize,
                io.x.offset_bytes,
                io.x.stride_bytes,
                8,
                count,
            )?,
        ),
        (
            "input y",
            byte_span(
                io.y.data as usize,
                io.y.offset_bytes,
                io.y.stride_bytes,
                8,
                count,
            )?,
        ),
        (
            "output x",
            byte_span(
                io.out_x.data as usize,
                io.out_x.offset_bytes,
                io.out_x.stride_bytes,
                8,
                count,
            )?,
        ),
        (
            "output y",
            byte_span(
                io.out_y.data as usize,
                io.out_y.offset_bytes,
                io.out_y.stride_bytes,
                8,
                count,
            )?,
        ),
    ];
    let status_span = byte_span(
        io.status.data as usize,
        io.status.offset_bytes,
        io.status.stride_bytes,
        1,
        count,
    )?;
    for (name, span) in &numeric_spans {
        if spans_overlap(*span, status_span) {
            return Err(Error::Buffer(format!("ambiguous overlap: {name}/status")));
        }
    }

    let input_bitmap = io
        .input_validity
        .as_ref()
        .map(|bitmap| bitmap_span(bitmap.data as usize, bitmap.bit_offset, count))
        .transpose()?
        .flatten();
    let output_bitmap = io
        .output_validity
        .as_ref()
        .map(|bitmap| bitmap_span(bitmap.data as usize, bitmap.bit_offset, count))
        .transpose()?
        .flatten();
    for (label, bitmap) in [
        ("input validity", input_bitmap),
        ("output validity", output_bitmap),
    ] {
        if let Some(bitmap) = bitmap {
            if spans_overlap(Some(bitmap), status_span) {
                return Err(Error::Buffer(format!("ambiguous overlap: {label}/status")));
            }
            for (name, span) in &numeric_spans {
                if spans_overlap(Some(bitmap), *span) {
                    return Err(Error::Buffer(format!("ambiguous overlap: {label}/{name}")));
                }
            }
        }
    }
    if let (Some(input), Some(output)) = (io.input_validity.as_ref(), io.output_validity.as_ref()) {
        let exact = input.data == output.data && input.bit_offset == output.bit_offset;
        if !exact && spans_overlap(input_bitmap, output_bitmap) {
            return Err(Error::Buffer(
                "ambiguous partial overlap: input validity/output validity".into(),
            ));
        }
    }
    if let Some(causes) = io.failure_causes.as_ref() {
        let causes_span = byte_span(
            causes.data as usize,
            causes.offset_bytes,
            causes.stride_bytes,
            1,
            count,
        )?;
        for (name, span) in numeric_spans.iter().chain(&[
            ("status", status_span),
            ("input validity", input_bitmap),
            ("output validity", output_bitmap),
        ]) {
            if spans_overlap(causes_span, *span) {
                return Err(Error::Buffer(format!(
                    "ambiguous overlap: failure causes/{name}"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn byte_span(
    base: usize,
    offset: usize,
    stride: usize,
    width: usize,
    count: usize,
) -> Result<Option<(usize, usize)>> {
    if count == 0 {
        return Ok(None);
    }
    let start = base
        .checked_add(offset)
        .ok_or_else(|| Error::Buffer("overlap address range overflow".into()))?;
    let end = start
        .checked_add(
            (count - 1)
                .checked_mul(stride)
                .ok_or_else(|| Error::Buffer("overlap address range overflow".into()))?,
        )
        .and_then(|address| address.checked_add(width))
        .ok_or_else(|| Error::Buffer("overlap address range overflow".into()))?;
    Ok(Some((start, end)))
}

pub(super) fn bitmap_span(
    base: usize,
    bit_offset: usize,
    count: usize,
) -> Result<Option<(usize, usize)>> {
    if count == 0 {
        return Ok(None);
    }
    let first_byte = bit_offset / 8;
    let end_byte = bit_offset
        .checked_add(count)
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or_else(|| Error::Buffer("bitmap overlap address range overflow".into()))?;
    let start = base
        .checked_add(first_byte)
        .ok_or_else(|| Error::Buffer("bitmap overlap address range overflow".into()))?;
    let end = base
        .checked_add(end_byte)
        .ok_or_else(|| Error::Buffer("bitmap overlap address range overflow".into()))?;
    Ok(Some((start, end)))
}

pub(super) fn validate_bitmap_address(base: usize, bit_offset: usize, count: usize) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let end_bit = bit_offset
        .checked_add(count)
        .ok_or_else(|| Error::Buffer("bitmap range overflow".into()))?;
    let end_byte = end_bit.div_ceil(8);
    base.checked_add(end_byte)
        .ok_or_else(|| Error::Buffer("bitmap address range overflow".into()))?;
    Ok(())
}

pub(super) fn spans_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    matches!((a, b), (Some((a0, a1)), Some((b0, b1))) if a0 < b1 && b0 < a1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolution::RowFailure;
    use crate::test_allocations::allocations;

    fn buffer(values: &mut [f64]) -> CBuffer {
        CBuffer {
            abi_size: std::mem::size_of::<CBuffer>() as u32,
            reserved: 0,
            data: values.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(values),
            offset_bytes: 0,
            stride_bytes: 8,
            count: values.len(),
        }
    }

    fn zeroed() -> CBuffer {
        CBuffer {
            abi_size: 0,
            reserved: 0,
            data: std::ptr::null_mut(),
            extent_bytes: 0,
            offset_bytes: 0,
            stride_bytes: 0,
            count: 0,
        }
    }

    #[test]
    fn two_ordinate_rows_require_zero_initialized_heights() {
        let mut columns = [[0.0; 2]; 6];
        let mut status = [0u8; 2];
        let [x, y, z, out_x, out_y, out_z] = &mut columns;
        let mut io = CTransformIo3d {
            abi_size: std::mem::size_of::<CTransformIo3d>() as u32,
            reserved: 0,
            x: buffer(x),
            y: buffer(y),
            z: zeroed(),
            out_x: buffer(out_x),
            out_y: buffer(out_y),
            out_z: zeroed(),
            input_validity: std::ptr::null(),
            output_validity: std::ptr::null_mut(),
            status: CStatus {
                abi_size: std::mem::size_of::<CStatus>() as u32,
                reserved: 0,
                data: status.as_mut_ptr(),
                extent_bytes: 2,
                offset_bytes: 0,
                stride_bytes: 1,
                count: 2,
            },
            failure_causes: std::ptr::null_mut(),
        };
        unsafe {
            assert_eq!(validate_io_3d(&io, 2).unwrap(), 2);
            validate_io_3d_outputs(&io, 2, 2).unwrap();
            assert!(validate_io_3d(&io, 3).is_err());
            io.z = buffer(z);
            io.out_z = buffer(out_z);
            assert_eq!(validate_io_3d(&io, 3).unwrap(), 2);
            let error = validate_io_3d(&io, 2).unwrap_err().to_string();
            assert!(error.contains("zero-initialized"), "{error}");
            io.z = zeroed();
            assert!(validate_io_3d(&io, 2).is_err());
        }
    }

    fn status(values: &mut [u8]) -> CStatus {
        CStatus {
            abi_size: std::mem::size_of::<CStatus>() as u32,
            reserved: 0,
            data: values.as_mut_ptr(),
            extent_bytes: values.len(),
            offset_bytes: 0,
            stride_bytes: 1,
            count: values.len(),
        }
    }

    /// `cugeo/proj/resolution.h`: route enqueue does not allocate. These
    /// validators are the per-call Rust work of `cugeo_proj_route_enqueue`.
    #[test]
    fn route_descriptor_validation_does_not_allocate() {
        const ROWS: usize = 9;
        let mut columns = [[0.0; ROWS]; 6];
        let mut statuses = [0u8; ROWS];
        let mut causes = [0u8; ROWS];
        let mut input_bits = [0xffu8; 2];
        let mut output_bits = [0u64; 1];
        let bitmap = |data: *mut u8, extent_bytes| CBitmap {
            abi_size: std::mem::size_of::<CBitmap>() as u32,
            reserved: 0,
            data,
            extent_bytes,
            bit_offset: 0,
            count: ROWS,
        };
        let input_validity = bitmap(input_bits.as_mut_ptr(), 2);
        let mut output_validity = bitmap(output_bits.as_mut_ptr().cast(), 8);
        let mut failure_causes = status(&mut causes);
        let [x, y, z, out_x, out_y, out_z] = &mut columns;
        let mut io = CTransformIo3d {
            abi_size: std::mem::size_of::<CTransformIo3d>() as u32,
            reserved: 0,
            x: buffer(x),
            y: buffer(y),
            z: buffer(z),
            out_x: buffer(out_x),
            out_y: buffer(out_y),
            out_z: buffer(out_z),
            input_validity: &input_validity,
            output_validity: &mut output_validity,
            status: status(&mut statuses),
            failure_causes: &mut failure_causes,
        };
        let validate = |io: &CTransformIo3d, dimensions| unsafe {
            let count = validate_io_3d(io, dimensions)?;
            validate_io_3d_outputs(io, count, dimensions)?;
            Ok::<_, Error>(count)
        };
        let (count, made) = allocations(|| validate(&io, 3));
        assert_eq!(count.unwrap(), ROWS);
        assert_eq!(made, 0, "three-ordinate rows");
        io.z = zeroed();
        io.out_z = zeroed();
        let (count, made) = allocations(|| validate(&io, 2));
        assert_eq!(count.unwrap(), ROWS);
        assert_eq!(made, 0, "two-ordinate rows");
    }

    #[test]
    fn rejects_overflowing_overlap_spans() {
        assert!(byte_span(usize::MAX, 1, 8, 8, 1).is_err());
        assert!(byte_span(0, 0, usize::MAX, 8, 3).is_err());
        assert!(bitmap_span(usize::MAX, 8, 1).is_err());
    }

    #[test]
    fn failure_causes_are_the_public_row_failure_bytes() {
        let failures = [
            None,
            Some(RowFailure::InvalidInput),
            Some(RowFailure::OutsideOperationDomain),
            Some(RowFailure::OutsideGrid),
            Some(RowFailure::GridNodata),
            Some(RowFailure::Numerical { proj_error: 0 }),
            Some(RowFailure::OutsideImplementationLimits),
        ];
        let encode = |bytes: Option<&mut [u8]>| {
            for (byte, failure) in bytes.unwrap().iter_mut().zip(failures) {
                *byte = failure.map_or(0, RowFailure::code);
            }
            Ok(())
        };
        let mut strided = [0xA5_u8; 15];
        let mut contiguous = [0xA5_u8; 9];
        for (bytes, stride, expected) in [
            (
                &mut strided[..],
                2,
                &[
                    0xA5, 0, 0xA5, 1, 0xA5, 2, 0xA5, 3, 0xA5, 4, 0xA5, 5, 0xA5, 6, 0xA5,
                ][..],
            ),
            (
                &mut contiguous[..],
                1,
                &[0xA5, 0, 1, 2, 3, 4, 5, 6, 0xA5][..],
            ),
        ] {
            let causes = CStatus {
                abi_size: std::mem::size_of::<CStatus>() as u32,
                reserved: 0,
                data: bytes.as_mut_ptr(),
                extent_bytes: bytes.len(),
                offset_bytes: 1,
                stride_bytes: stride,
                count: failures.len(),
            };
            unsafe { with_failure_causes(Some(&causes), failures.len(), encode).unwrap() };
            assert_eq!(bytes, expected, "stride {stride}");
        }
    }
}
