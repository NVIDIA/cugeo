// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use std::marker::PhantomData;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataType {
    U8 = 1,
    U16 = 2,
    F32 = 3,
}

impl DataType {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            1 => Ok(Self::U8),
            2 => Ok(Self::U16),
            3 => Ok(Self::F32),
            _ => Err(Error::Unsupported(format!("raster dtype code {value}"))),
        }
    }

    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::F32 => 4,
        }
    }

    pub(crate) fn validate_nodata(self, value: f64) -> Result<()> {
        let valid = match self {
            Self::U8 => value.is_finite() && value.fract() == 0.0 && (0.0..=255.0).contains(&value),
            Self::U16 => {
                value.is_finite() && value.fract() == 0.0 && (0.0..=65535.0).contains(&value)
            }
            Self::F32 => value.is_nan() || (value.is_finite() && (value as f32).is_finite()),
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "nodata {value} is not representable as {self:?}"
            )))
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Raster<'a> {
    pub(crate) data: *const u8,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
    pub band_stride: usize,
    pub dtype: DataType,
    _owner: PhantomData<&'a [u8]>,
}

#[derive(Debug)]
pub struct RasterMut<'a> {
    pub(crate) data: *mut u8,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub row_stride: usize,
    pub pixel_stride: usize,
    pub band_stride: usize,
    pub dtype: DataType,
    _owner: PhantomData<&'a mut [u8]>,
}

fn required_bytes(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element_size: usize,
) -> Result<usize> {
    if width == 0 || height == 0 || bands == 0 {
        return Ok(0);
    }
    (height - 1)
        .checked_mul(row_stride)
        .and_then(|value| value.checked_add((width - 1).checked_mul(pixel_stride)?))
        .and_then(|value| value.checked_add((bands - 1).checked_mul(band_stride)?))
        .and_then(|value| value.checked_add(element_size))
        .ok_or_else(|| Error::Buffer("raster byte range overflows size_t".into()))
}

#[cfg(any(feature = "nvtiff", feature = "nvimagecodec"))]
pub(crate) fn is_pitched_bip(
    width: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element: usize,
) -> bool {
    (bands == 1 || band_stride == element)
        && bands.checked_mul(element) == Some(pixel_stride)
        && width
            .checked_mul(pixel_stride)
            .is_some_and(|row| row_stride >= row)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_strides(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
) -> Result<usize> {
    validate_element_strides(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        dtype.size(),
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_element_strides(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element: usize,
) -> Result<usize> {
    if width == 0 || height == 0 || bands == 0 {
        return Err(Error::InvalidArgument(
            "raster width, height, and bands must be nonzero".into(),
        ));
    }
    if row_stride < element || pixel_stride < element || band_stride < element {
        return Err(Error::Buffer(
            "raster stride is smaller than its element".into(),
        ));
    }
    if row_stride % element != 0 || pixel_stride % element != 0 || band_stride % element != 0 {
        return Err(Error::Buffer("raster stride is misaligned".into()));
    }
    required_bytes(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        element,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_layout(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
) -> Result<()> {
    validate_element_layout(
        address,
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        dtype.size(),
    )
}

/// Checks a read-only span for native element sizes, including coordinate
/// types outside the imagery dtype enum. Overlapping samples are permitted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_element_layout(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element: usize,
) -> Result<()> {
    if !matches!(element, 1 | 2 | 4 | 8) {
        return Err(Error::InvalidArgument("invalid native element size".into()));
    }
    // Preserve the legacy validation precedence: malformed dimensions are an
    // argument error even when a caller also supplied a null pointer.
    if width == 0 || height == 0 || bands == 0 {
        return Err(Error::InvalidArgument(
            "raster width, height, and bands must be nonzero".into(),
        ));
    }
    if address == 0 {
        return Err(Error::Buffer("null raster pointer".into()));
    }
    let required = validate_element_strides(
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        element,
    )?;
    if address % element != 0 {
        return Err(Error::Buffer("raster pointer is misaligned".into()));
    }
    if required > extent {
        return Err(Error::Buffer(format!(
            "raster layout needs {required} bytes but extent is {extent}"
        )));
    }
    address
        .checked_add(extent)
        .ok_or_else(|| Error::Buffer("raster forward extent overflows address space".into()))?;
    address.checked_add(required).ok_or_else(|| {
        Error::Buffer("raster addressed byte range overflows address space".into())
    })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_mut_layout(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
) -> Result<()> {
    validate_layout(
        address,
        extent,
        width,
        height,
        bands,
        row_stride,
        pixel_stride,
        band_stride,
        dtype,
    )
}

impl Raster<'_> {
    pub(crate) fn layout(&self) -> Result<crate::memory::Layout> {
        crate::memory::Layout::classify(
            self.width,
            self.height,
            self.bands,
            self.row_stride,
            self.pixel_stride,
            self.band_stride,
            self.dtype,
        )
    }

    /// # Safety
    /// The described byte range must remain readable for `'a` and must not be
    /// mutated concurrently while an operation is using it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *const u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        dtype: DataType,
    ) -> Result<Self> {
        validate_layout(
            data as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        Ok(Self {
            data,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
            _owner: PhantomData,
        })
    }

    pub(crate) unsafe fn get(&self, row: usize, column: usize, band: usize) -> f64 {
        let offset = row * self.row_stride + column * self.pixel_stride + band * self.band_stride;
        match self.dtype {
            DataType::U8 => *self.data.add(offset) as f64,
            DataType::U16 => *(self.data.add(offset) as *const u16) as f64,
            DataType::F32 => *(self.data.add(offset) as *const f32) as f64,
        }
    }

    /// Returns the source element's exact native representation. Callers must
    /// keep the same bounds contract as [`Self::get`].
    pub(crate) unsafe fn get_native_bits(&self, row: usize, column: usize, band: usize) -> u32 {
        let offset = row * self.row_stride + column * self.pixel_stride + band * self.band_stride;
        match self.dtype {
            DataType::U8 => u32::from(*self.data.add(offset)),
            DataType::U16 => u32::from(*(self.data.add(offset) as *const u16)),
            DataType::F32 => (*(self.data.add(offset) as *const f32)).to_bits(),
        }
    }
}

impl RasterMut<'_> {
    pub(crate) fn layout(&self) -> Result<crate::memory::Layout> {
        crate::memory::Layout::classify(
            self.width,
            self.height,
            self.bands,
            self.row_stride,
            self.pixel_stride,
            self.band_stride,
            self.dtype,
        )
    }

    pub(crate) fn as_raster(&self) -> Raster<'_> {
        Raster {
            data: self.data.cast_const(),
            width: self.width,
            height: self.height,
            bands: self.bands,
            row_stride: self.row_stride,
            pixel_stride: self.pixel_stride,
            band_stride: self.band_stride,
            dtype: self.dtype,
            _owner: PhantomData,
        }
    }

    /// # Safety
    /// The described byte range must remain writable and exclusively borrowed
    /// for `'a` while an operation is using it. Writable samples must be disjoint,
    /// and must not overlap any input or other output used by the operation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *mut u8,
        extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        dtype: DataType,
    ) -> Result<Self> {
        validate_mut_layout(
            data as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        Ok(Self {
            data,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
            _owner: PhantomData,
        })
    }

    pub(crate) unsafe fn set(&mut self, row: usize, column: usize, band: usize, value: f64) {
        let offset = row * self.row_stride + column * self.pixel_stride + band * self.band_stride;
        match self.dtype {
            DataType::U8 => {
                *self.data.add(offset) = value.clamp(0.0, 255.0).round_ties_even() as u8
            }
            DataType::U16 => {
                *(self.data.add(offset) as *mut u16) =
                    value.clamp(0.0, 65535.0).round_ties_even() as u16
            }
            DataType::F32 => *(self.data.add(offset) as *mut f32) = value as f32,
        }
    }

    pub(crate) fn reborrow(&mut self) -> RasterMut<'_> {
        RasterMut {
            data: self.data,
            width: self.width,
            height: self.height,
            bands: self.bands,
            row_stride: self.row_stride,
            pixel_stride: self.pixel_stride,
            band_stride: self.band_stride,
            dtype: self.dtype,
            _owner: PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DataType, RasterMut};

    #[test]
    fn addressed_extent_and_alignment_remain_checked() {
        let mut storage = [0_u16; 12];
        for (row, pixel, band) in [(12, 6, 2), (4, 2, 8)] {
            let view = unsafe {
                RasterMut::from_raw(
                    storage.as_mut_ptr().cast(),
                    24,
                    2,
                    2,
                    3,
                    row,
                    pixel,
                    band,
                    DataType::U16,
                )
            };
            assert!(view.is_ok());
            let short = unsafe {
                RasterMut::from_raw(
                    storage.as_mut_ptr().cast(),
                    23,
                    2,
                    2,
                    3,
                    row,
                    pixel,
                    band,
                    DataType::U16,
                )
            };
            assert!(short.is_err());
        }
    }
}
