// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use std::marker::PhantomData;
use std::mem::{align_of, size_of};

#[derive(Clone, Copy, Debug)]
pub struct Buffer<'a> {
    pub(crate) data: *const u8,
    pub(crate) offset: usize,
    pub(crate) stride: usize,
    pub(crate) count: usize,
    _owner: PhantomData<&'a [u8]>,
}

#[derive(Debug)]
pub struct BufferMut<'a> {
    pub(crate) data: *mut u8,
    pub(crate) offset: usize,
    pub(crate) stride: usize,
    pub(crate) count: usize,
    _owner: PhantomData<&'a mut [u8]>,
}

#[derive(Clone, Copy, Debug)]
pub struct Validity<'a> {
    data: *const u8,
    extent: usize,
    bit_offset: usize,
    _owner: PhantomData<&'a [u8]>,
}

#[derive(Debug)]
pub struct ValidityMut<'a> {
    data: *mut u8,
    extent: usize,
    bit_offset: usize,
    _owner: PhantomData<&'a mut [u8]>,
}

// These views have the aliasing rules of the borrows in their `_owner`
// markers: shared views behave as `&[u8]` and exclusive views as `&mut [u8]`.
unsafe impl Send for Buffer<'_> {}
unsafe impl Sync for Buffer<'_> {}
unsafe impl Send for BufferMut<'_> {}
unsafe impl Send for Validity<'_> {}
unsafe impl Sync for Validity<'_> {}

impl<'a> Buffer<'a> {
    pub fn contiguous(values: &'a [f64]) -> Self {
        Self {
            data: values.as_ptr().cast(),
            offset: 0,
            stride: size_of::<f64>(),
            count: values.len(),
            _owner: PhantomData,
        }
    }

    /// # Safety
    /// `data..data+extent` must remain readable for `'a`.
    pub unsafe fn from_raw(
        data: *const u8,
        extent: usize,
        offset: usize,
        stride: usize,
        count: usize,
    ) -> Result<Self> {
        validate(
            data as usize,
            extent,
            offset,
            stride,
            count,
            size_of::<f64>(),
            align_of::<f64>(),
        )?;
        Ok(Self {
            data,
            offset,
            stride,
            count,
            _owner: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub(crate) unsafe fn get(&self, index: usize) -> f64 {
        *((self.data.add(self.offset + index * self.stride)) as *const f64)
    }

    pub(crate) fn split_at(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.count, "split point is beyond the buffer");
        let tail = Self {
            offset: self.offset + mid * self.stride,
            count: self.count - mid,
            ..self
        };
        (Self { count: mid, ..self }, tail)
    }
}

impl<'a> BufferMut<'a> {
    pub fn contiguous(values: &'a mut [f64]) -> Self {
        let count = values.len();
        Self {
            data: values.as_mut_ptr().cast(),
            offset: 0,
            stride: size_of::<f64>(),
            count,
            _owner: PhantomData,
        }
    }

    /// # Safety
    /// `data..data+extent` must remain writable and exclusively borrowed for `'a`.
    pub unsafe fn from_raw(
        data: *mut u8,
        extent: usize,
        offset: usize,
        stride: usize,
        count: usize,
    ) -> Result<Self> {
        validate(
            data as usize,
            extent,
            offset,
            stride,
            count,
            size_of::<f64>(),
            align_of::<f64>(),
        )?;
        Ok(Self {
            data,
            offset,
            stride,
            count,
            _owner: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub(crate) unsafe fn set(&mut self, index: usize, value: f64) {
        *((self.data.add(self.offset + index * self.stride)) as *mut f64) = value;
    }

    /// Splits the rows at `mid`. The stride is at least one element, so the
    /// two halves never share a byte.
    pub(crate) fn split_at(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.count, "split point is beyond the buffer");
        let tail = Self {
            data: self.data,
            offset: self.offset + mid * self.stride,
            stride: self.stride,
            count: self.count - mid,
            _owner: PhantomData,
        };
        (Self { count: mid, ..self }, tail)
    }
}

impl<'a> Validity<'a> {
    pub fn new(bytes: &'a [u8], bit_offset: usize, count: usize) -> Result<Self> {
        validate_bitmap(bytes.len(), bit_offset, count)?;
        Ok(Self {
            data: bytes.as_ptr(),
            extent: bytes.len(),
            bit_offset,
            _owner: PhantomData,
        })
    }

    /// # Safety
    /// `data..data+extent` must remain readable for `'a`. The caller must also
    /// ensure that concurrent writes do not race reads performed through this
    /// view. This constructor does not create a Rust reference, so a C caller
    /// may use the same allocation for an exact in-place output validity view.
    pub(crate) unsafe fn from_raw(
        data: *const u8,
        extent: usize,
        bit_offset: usize,
        count: usize,
    ) -> Result<Self> {
        validate_bitmap(extent, bit_offset, count)?;
        if count > 0 && data.is_null() {
            return Err(Error::Buffer(
                "null data pointer for non-empty bitmap".into(),
            ));
        }
        Ok(Self {
            data,
            extent,
            bit_offset,
            _owner: PhantomData,
        })
    }

    pub fn get(&self, index: usize) -> bool {
        let bit = self.bit_offset + index;
        debug_assert!(bit / 8 < self.extent);
        unsafe { *self.data.add(bit / 8) & (1 << (bit % 8)) != 0 }
    }

    pub(crate) fn split_at(self, mid: usize) -> (Self, Self) {
        let tail = Self {
            bit_offset: self.bit_offset + mid,
            ..self
        };
        (self, tail)
    }
}

impl<'a> ValidityMut<'a> {
    pub fn new(bytes: &'a mut [u8], bit_offset: usize, count: usize) -> Result<Self> {
        validate_bitmap(bytes.len(), bit_offset, count)?;
        Ok(Self {
            data: bytes.as_mut_ptr(),
            extent: bytes.len(),
            bit_offset,
            _owner: PhantomData,
        })
    }

    /// # Safety
    /// `data..data+extent` must remain writable for `'a`. The caller must
    /// ensure exclusive writes. Exact aliasing with a raw input validity view
    /// is supported when each input bit is read before that bit is written.
    pub(crate) unsafe fn from_raw(
        data: *mut u8,
        extent: usize,
        bit_offset: usize,
        count: usize,
    ) -> Result<Self> {
        validate_bitmap(extent, bit_offset, count)?;
        if count > 0 && data.is_null() {
            return Err(Error::Buffer(
                "null data pointer for non-empty bitmap".into(),
            ));
        }
        Ok(Self {
            data,
            extent,
            bit_offset,
            _owner: PhantomData,
        })
    }

    pub fn set(&mut self, index: usize, valid: bool) {
        let bit = self.bit_offset + index;
        let mask = 1 << (bit % 8);
        debug_assert!(bit / 8 < self.extent);
        let byte = unsafe { &mut *self.data.add(bit / 8) };
        if valid {
            *byte |= mask;
        } else {
            *byte &= !mask;
        }
    }
}

pub(crate) fn validate(
    base: usize,
    extent: usize,
    offset: usize,
    stride: usize,
    count: usize,
    element: usize,
    alignment: usize,
) -> Result<()> {
    if stride < element {
        return Err(Error::Buffer("stride is smaller than the element".into()));
    }
    if stride % alignment != 0 {
        return Err(Error::Buffer("stride is misaligned".into()));
    }
    let address = base
        .checked_add(offset)
        .ok_or_else(|| Error::Buffer("address overflow".into()))?;
    if count > 0 && base == 0 {
        return Err(Error::Buffer(
            "null data pointer for non-empty buffer".into(),
        ));
    }
    if address % alignment != 0 {
        return Err(Error::Buffer("data offset is misaligned".into()));
    }
    let used = if count == 0 {
        offset
    } else {
        offset
            .checked_add(
                (count - 1)
                    .checked_mul(stride)
                    .ok_or_else(|| Error::Buffer("stride overflow".into()))?,
            )
            .and_then(|v| v.checked_add(element))
            .ok_or_else(|| Error::Buffer("buffer range overflow".into()))?
    };
    if used > extent {
        return Err(Error::Buffer(format!(
            "buffer needs {used} bytes but extent is {extent}"
        )));
    }
    base.checked_add(used)
        .ok_or_else(|| Error::Buffer("allocation address range overflow".into()))?;
    Ok(())
}

/// Device kernels update a partial validity byte through the aligned word that
/// contains it.
#[cfg(any(test, feature = "cuda"))]
pub(crate) const BITMAP_WORD_BYTES: usize = 4;

/// Reject a device output bitmap whose partial first or last byte lies in an
/// aligned word that extends outside the bitmap extent.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn validate_bitmap_words(
    base: usize,
    extent: usize,
    bit_offset: usize,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let end_bit = bit_offset
        .checked_add(count)
        .ok_or_else(|| Error::Buffer("bitmap range overflow".into()))?;
    let first = bit_offset / 8;
    let last = (end_bit - 1) / 8;
    let partial_first = bit_offset % 8 != 0 || end_bit - first * 8 < 8;
    let partial_last = end_bit % 8 != 0;
    for (partial, byte) in [(partial_first, first), (partial_last, last)] {
        if !partial {
            continue;
        }
        let address = base
            .checked_add(byte)
            .ok_or_else(|| Error::Buffer("bitmap address range overflow".into()))?;
        let word = address - address % BITMAP_WORD_BYTES;
        if word < base || word - base + BITMAP_WORD_BYTES > extent {
            return Err(Error::Buffer(format!(
                "output validity byte {byte} is partial and its aligned {BITMAP_WORD_BYTES}-byte word extends outside the {extent}-byte extent; device output validity must span whole aligned words"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_bitmap(extent: usize, bit_offset: usize, count: usize) -> Result<()> {
    let bits = bit_offset
        .checked_add(count)
        .ok_or_else(|| Error::Buffer("bitmap range overflow".into()))?;
    let bytes = bits
        .checked_add(7)
        .ok_or_else(|| Error::Buffer("bitmap range overflow".into()))?
        / 8;
    if bytes > extent {
        return Err(Error::Buffer(format!(
            "bitmap needs {bytes} bytes but extent is {extent}"
        )));
    }
    Ok(())
}

pub(crate) fn same_layout(
    a_base: usize,
    a_offset: usize,
    a_stride: usize,
    b_base: usize,
    b_offset: usize,
    b_stride: usize,
) -> bool {
    a_base == b_base && a_offset == b_offset && a_stride == b_stride
}

pub(crate) fn may_overlap(
    a_base: usize,
    a_offset: usize,
    a_stride: usize,
    b_base: usize,
    b_offset: usize,
    b_stride: usize,
    count: usize,
) -> bool {
    if count == 0 {
        return false;
    }
    let span_end = |base: usize, offset: usize, stride: usize| {
        base.checked_add(offset)?.checked_add(
            (count - 1)
                .checked_mul(stride)?
                .checked_add(std::mem::size_of::<f64>())?,
        )
    };
    let Some(a_first) = a_base.checked_add(a_offset) else {
        return true;
    };
    let Some(b_first) = b_base.checked_add(b_offset) else {
        return true;
    };
    let Some(a_last) = span_end(a_base, a_offset, a_stride) else {
        return true;
    };
    let Some(b_last) = span_end(b_base, b_offset, b_stride) else {
        return true;
    };
    if a_last <= b_first || b_last <= a_first {
        return false;
    }
    if a_stride == b_stride {
        if a_stride == 0 {
            return true;
        }
        let delta = a_first.abs_diff(b_first) % a_stride;
        return delta < std::mem::size_of::<f64>() || a_stride - delta < std::mem::size_of::<f64>();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflow_even_for_empty_descriptor() {
        let result = unsafe { Buffer::from_raw(usize::MAX as *const u8, 0, 1, 8, 0) };
        assert!(result.is_err());
        let allocation_overflow =
            unsafe { Buffer::from_raw((usize::MAX - 7) as *const u8, 8, 0, 8, 1) };
        assert!(allocation_overflow.is_err());
    }

    #[test]
    fn device_bitmap_words_must_lie_inside_the_extent() {
        let aligned = 0x1000;
        assert!(validate_bitmap_words(aligned, 1, 0, 5).is_err());
        assert!(validate_bitmap_words(aligned, 4, 0, 5).is_ok());
        assert!(validate_bitmap_words(aligned, 1, 0, 8).is_ok());
        assert!(validate_bitmap_words(aligned, 4, 3, 5).is_ok());
        assert!(validate_bitmap_words(aligned, 5, 32, 3).is_err());
        assert!(validate_bitmap_words(aligned, 8, 32, 3).is_ok());
        assert!(validate_bitmap_words(aligned + 1, 3, 0, 5).is_err());
        assert!(validate_bitmap_words(aligned + 1, 3, 8, 16).is_ok());
        assert!(validate_bitmap_words(aligned + 3, 5, 8, 4).is_ok());
        assert!(validate_bitmap_words(aligned + 3, 5, 4, 4).is_err());
        assert!(validate_bitmap_words(aligned, 0, 0, 0).is_ok());
    }

    #[test]
    fn supports_sliced_bitmap() {
        let bytes = [0b0010_1000];
        let v = Validity::new(&bytes, 2, 4).unwrap();
        assert_eq!(
            (0..4).map(|i| v.get(i)).collect::<Vec<_>>(),
            [false, true, false, true]
        );
    }

    #[test]
    fn recognizes_aos_fields_as_disjoint() {
        assert!(!may_overlap(0x1000, 0, 16, 0x1000, 8, 16, 10));
    }

    #[test]
    fn conservatively_reports_overlap_when_address_arithmetic_overflows() {
        assert!(may_overlap(usize::MAX, 1, 8, 0x1000, 0, 8, 1));
        assert!(may_overlap(0x1000, 0, usize::MAX, 0x2000, 0, 8, 3));
    }
}
