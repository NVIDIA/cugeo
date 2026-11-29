// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, non-owning raster-memory views and stride-derived layout vocabulary.
//!
//! Logical indexing is always `(row, column, band)`. `data` points at logical
//! element `(0, 0, 0)`, and `extent_bytes` describes only the accessible
//! forward range beginning at that logical origin. Strides, not [`Layout`],
//! remain authoritative.

use crate::raster::{validate_layout, validate_mut_layout, validate_strides};
use crate::{Error, Result};
use std::fmt;
use std::mem::size_of_val;

pub use crate::layout_copy::{
    copy_layout_host, LayoutCopyBackend, LayoutCopyPath, LayoutCopyReceipt, PreparedLayoutCopyHost,
    PreparedLayoutCopyMemoryInfo, PreparedLayoutCopyOptions, PreparedLayoutCopyPolicy,
    PreparedLayoutCopyReceipt, PreparedLayoutCopyRoute,
};
pub use crate::raster::{DataType, Raster, RasterMut};

/// The memory domain containing a raster allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Residency {
    /// Ordinary host-addressable memory.
    #[default]
    Host,
    /// Page-locked host-addressable memory.
    PinnedHost,
    /// CUDA device memory, valid in the operation's owning CUDA context.
    CudaDevice,
}

impl Residency {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::PinnedHost => "pinned-host",
            Self::CudaDevice => "cuda-device",
        }
    }

    pub const fn is_host_accessible(self) -> bool {
        matches!(self, Self::Host | Self::PinnedHost)
    }
}

impl fmt::Display for Residency {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The broad interleave class recognized from authoritative strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayoutClass {
    /// Band interleaved by pixel (HWC presentation).
    Bip,
    /// Band interleaved by line (row-band-column presentation).
    Bil,
    /// Band sequential (CHW presentation).
    Bsq,
    /// Valid strides that do not match a recognized interleave pattern.
    GeneralStrided,
}

impl LayoutClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bip => "bip",
            Self::Bil => "bil",
            Self::Bsq => "bsq",
            Self::GeneralStrided => "general-strided",
        }
    }
}

impl fmt::Display for LayoutClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// An exact layout recognized from a raster's dimensions and byte strides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    TightlyPackedBip,
    PitchedBip,
    TightlyPackedBil,
    PitchedBil,
    TightlyPackedBsq,
    PitchedBsq,
    /// Contiguous one-band pixels with an adequate row pitch. The row stride
    /// separately identifies whether physical row padding is present.
    SingleBandPacked,
    GeneralStrided,
}

impl Layout {
    /// Classifies validated positive, sample-aligned byte strides.
    #[allow(clippy::too_many_arguments)]
    pub fn classify(
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        dtype: DataType,
    ) -> Result<Self> {
        validate_strides(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        classify_valid_strides(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype.size(),
        )
    }

    /// Classifies a stride tuple already validated by an operation whose
    /// element type is outside the public three-dtype imagery enum (currently
    /// composite Float64 output only).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn classify_validated_element_size(
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        element_bytes: usize,
    ) -> Result<Self> {
        classify_valid_strides(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            element_bytes,
        )
    }

    /// Returns the broad interleave class, or `None` when a one-band view is
    /// physically both interleaved and planar.
    pub const fn class(self) -> Option<LayoutClass> {
        match self {
            Self::TightlyPackedBip | Self::PitchedBip => Some(LayoutClass::Bip),
            Self::TightlyPackedBil | Self::PitchedBil => Some(LayoutClass::Bil),
            Self::TightlyPackedBsq | Self::PitchedBsq => Some(LayoutClass::Bsq),
            Self::SingleBandPacked => None,
            Self::GeneralStrided => Some(LayoutClass::GeneralStrided),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TightlyPackedBip => "tightly-packed-bip",
            Self::PitchedBip => "pitched-bip",
            Self::TightlyPackedBil => "tightly-packed-bil",
            Self::PitchedBil => "pitched-bil",
            Self::TightlyPackedBsq => "tightly-packed-bsq",
            Self::PitchedBsq => "pitched-bsq",
            Self::SingleBandPacked => "single-band-packed",
            Self::GeneralStrided => "general-strided",
        }
    }
}

/// Internal compute-oriented reduction of the exact stride-derived layout.
///
/// This is the only classifier used by raster compute dispatch. In particular,
/// callers cannot promote BIL or an arbitrary valid stride tuple into a
/// recognized fast route by attaching a layout label elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ComputeLayout {
    SingleBand,
    Bip,
    Bsq,
    Generic,
}

impl ComputeLayout {
    pub(crate) const fn from_layout(layout: Layout) -> Self {
        match layout {
            Layout::SingleBandPacked => Self::SingleBand,
            Layout::TightlyPackedBip | Layout::PitchedBip => Self::Bip,
            Layout::TightlyPackedBsq | Layout::PitchedBsq => Self::Bsq,
            Layout::TightlyPackedBil | Layout::PitchedBil | Layout::GeneralStrided => Self::Generic,
        }
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

fn checked_mul(left: usize, right: usize, description: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| Error::ResourceLimit(format!("{description} overflows size_t")))
}

#[allow(clippy::too_many_arguments)]
fn classify_valid_strides(
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    element: usize,
) -> Result<Layout> {
    let packed_row = checked_mul(width, element, "packed raster row")?;
    if bands == 1 && pixel_stride == element && row_stride >= packed_row {
        return Ok(Layout::SingleBandPacked);
    }

    let bip_pixel = checked_mul(bands, element, "BIP pixel")?;
    let bip_row = checked_mul(width, bip_pixel, "BIP row")?;
    if band_stride == element && pixel_stride == bip_pixel && row_stride >= bip_row {
        return Ok(if row_stride == bip_row {
            Layout::TightlyPackedBip
        } else {
            Layout::PitchedBip
        });
    }

    let bil_row = checked_mul(bands, band_stride, "BIL row")?;
    if pixel_stride == element && band_stride >= packed_row && row_stride >= bil_row {
        return Ok(if band_stride == packed_row && row_stride == bil_row {
            Layout::TightlyPackedBil
        } else {
            Layout::PitchedBil
        });
    }

    let bsq_plane = checked_mul(height, row_stride, "BSQ plane")?;
    if pixel_stride == element && row_stride >= packed_row && band_stride >= bsq_plane {
        return Ok(if row_stride == packed_row && band_stride == bsq_plane {
            Layout::TightlyPackedBsq
        } else {
            Layout::PitchedBsq
        });
    }

    Ok(Layout::GeneralStrided)
}

mod sealed {
    pub trait Sealed {}

    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// A native imagery sample supported by the general raster view contract.
pub trait RasterSample: sealed::Sealed {
    const DATA_TYPE: DataType;
}

impl RasterSample for u8 {
    const DATA_TYPE: DataType = DataType::U8;
}

impl RasterSample for u16 {
    const DATA_TYPE: DataType = DataType::U16;
}

impl RasterSample for f32 {
    const DATA_TYPE: DataType = DataType::F32;
}

/// A validated, non-owning read-only raster view.
#[derive(Clone, Copy, Debug)]
pub struct RasterView<'a> {
    raster: Raster<'a>,
    extent_bytes: usize,
    residency: Residency,
    layout: Layout,
}

impl<'a> RasterView<'a> {
    /// Creates a host view over a typed slice with explicit byte strides.
    #[allow(clippy::too_many_arguments)]
    pub fn new<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        // SAFETY: the slice proves alignment, readable extent, and lifetime.
        unsafe {
            Self::from_raw(
                data.as_ptr().cast(),
                size_of_val(data),
                width,
                height,
                bands,
                row_stride_bytes,
                pixel_stride_bytes,
                band_stride_bytes,
                T::DATA_TYPE,
                Residency::Host,
            )
        }
    }

    /// Named equivalent of [`Self::new`] for callers that prefer to make the
    /// borrowed storage explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn from_slice<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
        )
    }

    pub fn bip<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let pixel = checked_mul(bands, element, "BIP pixel")?;
        let row = checked_mul(width, pixel, "BIP row")?;
        Self::new(data, width, height, bands, row, pixel, element)
    }

    pub fn pitched_bip<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let pixel = checked_mul(bands, element, "BIP pixel")?;
        Self::new(data, width, height, bands, row_stride_bytes, pixel, element)
    }

    pub fn bil<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let band = checked_mul(width, element, "BIL band line")?;
        let row = checked_mul(bands, band, "BIL row")?;
        Self::new(data, width, height, bands, row, element, band)
    }

    pub fn pitched_bil<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        band_stride_bytes: usize,
        row_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            T::DATA_TYPE.size(),
            band_stride_bytes,
        )
    }

    pub fn bsq<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let row = checked_mul(width, element, "BSQ row")?;
        let band = checked_mul(height, row, "BSQ plane")?;
        Self::new(data, width, height, bands, row, element, band)
    }

    pub fn pitched_bsq<T: RasterSample>(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            T::DATA_TYPE.size(),
            band_stride_bytes,
        )
    }

    /// Creates a view from a logical-origin pointer and forward byte extent.
    ///
    /// # Safety
    ///
    /// `data` must identify the memory domain declared by `residency`. The
    /// validated addressed range must remain readable for `'a`, and callers
    /// must use the view only with operations supporting that residency. A
    /// CUDA-device pointer must be valid in the operation's owning context and
    /// must never be host-dereferenced.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *const u8,
        extent_bytes: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        dtype: DataType,
        residency: Residency,
    ) -> Result<Self> {
        let raster = Raster::from_raw(
            data,
            extent_bytes,
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        let layout = Layout::classify(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        Ok(Self {
            raster,
            extent_bytes,
            residency,
            layout,
        })
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.raster.data
    }

    pub const fn extent_bytes(&self) -> usize {
        self.extent_bytes
    }

    pub const fn width(&self) -> usize {
        self.raster.width
    }

    pub const fn height(&self) -> usize {
        self.raster.height
    }

    pub const fn bands(&self) -> usize {
        self.raster.bands
    }

    pub const fn shape(&self) -> [usize; 3] {
        [self.raster.height, self.raster.width, self.raster.bands]
    }

    pub const fn row_stride_bytes(&self) -> usize {
        self.raster.row_stride
    }

    pub const fn pixel_stride_bytes(&self) -> usize {
        self.raster.pixel_stride
    }

    pub const fn band_stride_bytes(&self) -> usize {
        self.raster.band_stride
    }

    pub const fn strides_bytes(&self) -> [usize; 3] {
        [
            self.raster.row_stride,
            self.raster.pixel_stride,
            self.raster.band_stride,
        ]
    }

    pub const fn dtype(&self) -> DataType {
        self.raster.dtype
    }

    pub const fn residency(&self) -> Residency {
        self.residency
    }

    pub const fn layout(&self) -> Layout {
        self.layout
    }

    pub const fn layout_class(&self) -> Option<LayoutClass> {
        self.layout.class()
    }

    /// Reborrows this view through the compatibility raster type.
    pub fn as_raster(&self) -> Raster<'_> {
        self.raster
    }

    /// Converts this view into the compatibility raster type without changing
    /// its pointer, shape, or strides.
    pub fn into_raster(self) -> Raster<'a> {
        self.raster
    }
}

/// A validated, non-owning writable raster view.
#[derive(Debug)]
pub struct RasterViewMut<'a> {
    raster: RasterMut<'a>,
    extent_bytes: usize,
    residency: Residency,
    layout: Layout,
}

impl<'a> RasterViewMut<'a> {
    /// Creates a writable host view over a typed slice with explicit byte
    /// strides.
    ///
    /// # Safety
    /// Writable samples must be disjoint. They must not overlap inputs or other
    /// outputs used by the operation, including outstanding executions.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        let extent_bytes = size_of_val(data);
        // SAFETY: the mutable slice proves alignment, writable extent,
        // exclusive lifetime, and absence of an external safe alias.
        unsafe {
            Self::from_raw(
                data.as_mut_ptr().cast(),
                extent_bytes,
                width,
                height,
                bands,
                row_stride_bytes,
                pixel_stride_bytes,
                band_stride_bytes,
                T::DATA_TYPE,
                Residency::Host,
            )
        }
    }

    /// Named equivalent of [`Self::new`] for callers that prefer to make the
    /// exclusive storage borrow explicit.
    ///
    /// # Safety
    /// The caller must satisfy [`Self::new`]'s sample and operation non-overlap requirements.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_slice<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
        )
    }

    pub fn bip<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let pixel = checked_mul(bands, element, "BIP pixel")?;
        let row = checked_mul(width, pixel, "BIP row")?;
        unsafe { Self::new(data, width, height, bands, row, pixel, element) }
    }

    /// Creates a pitched writable view.
    ///
    /// # Safety
    /// The caller must satisfy [`Self::new`]'s sample and operation non-overlap requirements.
    pub unsafe fn pitched_bip<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let pixel = checked_mul(bands, element, "BIP pixel")?;
        Self::new(data, width, height, bands, row_stride_bytes, pixel, element)
    }

    pub fn bil<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let band = checked_mul(width, element, "BIL band line")?;
        let row = checked_mul(bands, band, "BIL row")?;
        unsafe { Self::new(data, width, height, bands, row, element, band) }
    }

    /// Creates a pitched writable view.
    ///
    /// # Safety
    /// The caller must satisfy [`Self::new`]'s sample and operation non-overlap requirements.
    pub unsafe fn pitched_bil<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
        band_stride_bytes: usize,
        row_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            T::DATA_TYPE.size(),
            band_stride_bytes,
        )
    }

    pub fn bsq<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self> {
        let element = T::DATA_TYPE.size();
        let row = checked_mul(width, element, "BSQ row")?;
        let band = checked_mul(height, row, "BSQ plane")?;
        unsafe { Self::new(data, width, height, bands, row, element, band) }
    }

    /// Creates a pitched writable view.
    ///
    /// # Safety
    /// The caller must satisfy [`Self::new`]'s sample and operation non-overlap requirements.
    pub unsafe fn pitched_bsq<T: RasterSample>(
        data: &'a mut [T],
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        Self::new(
            data,
            width,
            height,
            bands,
            row_stride_bytes,
            T::DATA_TYPE.size(),
            band_stride_bytes,
        )
    }

    /// Creates a writable view from a logical-origin pointer and forward byte
    /// extent.
    ///
    /// # Safety
    ///
    /// `data` must identify the memory domain declared by `residency`. The
    /// validated addressed range must remain exclusively writable for `'a`,
    /// writable samples must be disjoint from each other and from operation inputs
    /// and other outputs, including in-flight executions. Callers must use the view only with operations supporting that
    /// residency. A CUDA-device pointer must be valid in the operation's
    /// owning context and must never be host-dereferenced.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw(
        data: *mut u8,
        extent_bytes: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        dtype: DataType,
        residency: Residency,
    ) -> Result<Self> {
        let raster = RasterMut::from_raw(
            data,
            extent_bytes,
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        let layout = Layout::classify(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            dtype,
        )?;
        Ok(Self {
            raster,
            extent_bytes,
            residency,
            layout,
        })
    }

    pub const fn as_ptr(&self) -> *const u8 {
        self.raster.data
    }

    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.raster.data
    }

    pub const fn extent_bytes(&self) -> usize {
        self.extent_bytes
    }

    pub const fn width(&self) -> usize {
        self.raster.width
    }

    pub const fn height(&self) -> usize {
        self.raster.height
    }

    pub const fn bands(&self) -> usize {
        self.raster.bands
    }

    pub const fn shape(&self) -> [usize; 3] {
        [self.raster.height, self.raster.width, self.raster.bands]
    }

    pub const fn row_stride_bytes(&self) -> usize {
        self.raster.row_stride
    }

    pub const fn pixel_stride_bytes(&self) -> usize {
        self.raster.pixel_stride
    }

    pub const fn band_stride_bytes(&self) -> usize {
        self.raster.band_stride
    }

    pub const fn strides_bytes(&self) -> [usize; 3] {
        [
            self.raster.row_stride,
            self.raster.pixel_stride,
            self.raster.band_stride,
        ]
    }

    pub const fn dtype(&self) -> DataType {
        self.raster.dtype
    }

    pub const fn residency(&self) -> Residency {
        self.residency
    }

    pub const fn layout(&self) -> Layout {
        self.layout
    }

    pub const fn layout_class(&self) -> Option<LayoutClass> {
        self.layout.class()
    }

    /// Creates a read-only reborrow without changing memory semantics.
    pub fn as_view(&self) -> RasterView<'_> {
        let raster = unsafe {
            Raster::from_raw(
                self.raster.data,
                self.extent_bytes,
                self.raster.width,
                self.raster.height,
                self.raster.bands,
                self.raster.row_stride,
                self.raster.pixel_stride,
                self.raster.band_stride,
                self.raster.dtype,
            )
        }
        .expect("a validated mutable raster remains a valid read-only raster");
        RasterView {
            raster,
            extent_bytes: self.extent_bytes,
            residency: self.residency,
            layout: self.layout,
        }
    }

    /// Reborrows this view through the compatibility writable raster type.
    pub fn as_raster_mut(&mut self) -> RasterMut<'_> {
        self.raster.reborrow()
    }

    /// Reborrows the writable view while preserving its complete metadata.
    pub fn reborrow(&mut self) -> RasterViewMut<'_> {
        RasterViewMut {
            raster: self.raster.reborrow(),
            extent_bytes: self.extent_bytes,
            residency: self.residency,
            layout: self.layout,
        }
    }

    /// Converts this view into the compatibility writable raster type without
    /// changing its pointer, shape, or strides.
    pub fn into_raster_mut(self) -> RasterMut<'a> {
        self.raster
    }
}

/// Returns the forward byte extent required by a logical raster layout.
#[allow(clippy::too_many_arguments)]
pub fn required_extent_bytes(
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    dtype: DataType,
) -> Result<usize> {
    validate_strides(
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        dtype,
    )
}

/// Validates a complete read-only logical-origin/forward-extent descriptor.
#[allow(clippy::too_many_arguments)]
pub fn validate_raster_view(
    address: usize,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    dtype: DataType,
) -> Result<Layout> {
    validate_layout(
        address,
        extent_bytes,
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        dtype,
    )?;
    Layout::classify(
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        dtype,
    )
}

/// Validates a complete writable logical-origin/forward-extent descriptor,
/// without proving sample or operation non-overlap, which is a caller obligation.
#[allow(clippy::too_many_arguments)]
pub fn validate_raster_view_mut(
    address: usize,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    dtype: DataType,
) -> Result<Layout> {
    validate_mut_layout(
        address,
        extent_bytes,
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        dtype,
    )?;
    Layout::classify(
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        dtype,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_recognized_multiband_layouts() {
        let cases = [
            ((32, 8, 2), Layout::TightlyPackedBip),
            ((40, 8, 2), Layout::PitchedBip),
            ((32, 2, 8), Layout::TightlyPackedBil),
            ((44, 2, 10), Layout::PitchedBil),
            ((8, 2, 24), Layout::TightlyPackedBsq),
            ((10, 2, 32), Layout::PitchedBsq),
            ((42, 10, 2), Layout::GeneralStrided),
        ];
        for ((row, pixel, band), expected) in cases {
            assert_eq!(
                Layout::classify(4, 3, 4, row, pixel, band, DataType::U16).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn compute_layout_reduction_has_one_explicit_route_for_every_exact_layout() {
        let cases = [
            (Layout::SingleBandPacked, ComputeLayout::SingleBand),
            (Layout::TightlyPackedBip, ComputeLayout::Bip),
            (Layout::PitchedBip, ComputeLayout::Bip),
            (Layout::TightlyPackedBsq, ComputeLayout::Bsq),
            (Layout::PitchedBsq, ComputeLayout::Bsq),
            (Layout::TightlyPackedBil, ComputeLayout::Generic),
            (Layout::PitchedBil, ComputeLayout::Generic),
            (Layout::GeneralStrided, ComputeLayout::Generic),
        ];
        for (layout, expected) in cases {
            assert_eq!(ComputeLayout::from_layout(layout), expected);
        }
    }

    #[test]
    fn classifies_single_band_without_claiming_an_interleave() {
        assert_eq!(
            Layout::classify(4, 3, 1, 8, 2, 7778, DataType::U16).unwrap(),
            Layout::SingleBandPacked
        );
        assert_eq!(
            Layout::classify(4, 3, 1, 16, 2, 2, DataType::U16).unwrap(),
            Layout::SingleBandPacked
        );
    }

    #[test]
    fn safe_packed_constructors_preserve_shape_dtype_and_extent() {
        let bip = [0_u16; 24];
        let view = RasterView::bip(&bip, 4, 2, 3).unwrap();
        assert_eq!(view.shape(), [2, 4, 3]);
        assert_eq!(view.strides_bytes(), [24, 6, 2]);
        assert_eq!(view.dtype(), DataType::U16);
        assert_eq!(view.extent_bytes(), 48);
        assert_eq!(view.residency(), Residency::Host);
        assert_eq!(view.layout(), Layout::TightlyPackedBip);

        let bil = RasterView::bil(&bip, 4, 2, 3).unwrap();
        assert_eq!(bil.strides_bytes(), [24, 2, 8]);
        assert_eq!(bil.layout(), Layout::TightlyPackedBil);

        let bsq = RasterView::bsq(&bip, 4, 2, 3).unwrap();
        assert_eq!(bsq.strides_bytes(), [8, 2, 16]);
        assert_eq!(bsq.layout(), Layout::TightlyPackedBsq);
    }

    #[test]
    fn pitched_constructors_validate_padding_and_extent() {
        let mut bip = [0_u16; 32];
        let view = unsafe { RasterViewMut::pitched_bip(&mut bip, 4, 2, 3, 32) }.unwrap();
        assert_eq!(view.layout(), Layout::PitchedBip);

        let mut bil = [0_u16; 36];
        let view = unsafe { RasterViewMut::pitched_bil(&mut bil, 4, 2, 3, 10, 36) }.unwrap();
        assert_eq!(view.layout(), Layout::PitchedBil);

        let mut bsq = [0_u16; 48];
        let view = unsafe { RasterViewMut::pitched_bsq(&mut bsq, 4, 2, 3, 12, 32) }.unwrap();
        assert_eq!(view.layout(), Layout::PitchedBsq);
    }

    #[test]
    fn read_only_aliases_remain_supported() {
        let bytes = [0_u8; 3];
        let read = RasterView::new(&bytes, 2, 2, 1, 1, 1, 1).unwrap();
        assert_eq!(read.layout(), Layout::GeneralStrided);
    }

    #[test]
    fn valid_injective_general_writable_layout_is_accepted() {
        let mut bytes = [0_u8; 16];
        let view = unsafe { RasterViewMut::new(&mut bytes, 2, 2, 2, 11, 3, 1) }.unwrap();
        assert_eq!(view.layout(), Layout::GeneralStrided);
        assert_eq!(view.layout_class(), Some(LayoutClass::GeneralStrided));
    }

    #[test]
    fn rejects_zero_misaligned_short_and_overflowing_layouts() {
        let values = [0_u16; 8];
        assert!(RasterView::new(&values, 0, 1, 1, 2, 2, 2).is_err());
        assert!(RasterView::new(&values, 1, 1, 1, 1, 2, 2).is_err());
        assert!(RasterView::new(&values, 9, 1, 1, 18, 2, 2).is_err());
        assert!(Layout::classify(usize::MAX, 2, 1, 2, 2, 2, DataType::U16).is_err());
    }

    #[test]
    fn raw_constructor_checks_pointer_and_forward_extent_overflow() {
        let null = unsafe {
            RasterView::from_raw(
                std::ptr::null(),
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                DataType::U8,
                Residency::CudaDevice,
            )
        };
        assert!(null.is_err());

        let misaligned = unsafe {
            RasterView::from_raw(
                1_usize as *const u8,
                2,
                1,
                1,
                1,
                2,
                2,
                2,
                DataType::U16,
                Residency::CudaDevice,
            )
        };
        assert!(misaligned
            .unwrap_err()
            .to_string()
            .contains("pointer is misaligned"));

        let high = (usize::MAX - 1) as *const u8;
        let overflow = unsafe {
            RasterView::from_raw(
                high,
                4,
                1,
                1,
                1,
                1,
                1,
                1,
                DataType::U8,
                Residency::CudaDevice,
            )
        };
        assert!(overflow
            .unwrap_err()
            .to_string()
            .contains("forward extent overflows"));
    }

    #[test]
    fn logical_origin_extent_is_not_rebased_to_the_allocation() {
        let data = [0_u16; 20];
        let tail = &data[4..];
        let view = unsafe {
            RasterView::from_raw(
                tail.as_ptr().cast(),
                24,
                3,
                2,
                2,
                12,
                4,
                2,
                DataType::U16,
                Residency::Host,
            )
        }
        .unwrap();
        assert_eq!(view.as_ptr(), tail.as_ptr().cast());
        assert_eq!(view.extent_bytes(), 24);
        assert_eq!(
            required_extent_bytes(3, 2, 2, 12, 4, 2, DataType::U16).unwrap(),
            24
        );
    }

    #[test]
    fn mutable_read_only_reborrow_keeps_metadata() {
        let mut data = [0_f32; 12];
        let mut view = RasterViewMut::bsq(&mut data, 3, 2, 2).unwrap();
        {
            let read = view.as_view();
            assert_eq!(read.shape(), view.shape());
            assert_eq!(read.strides_bytes(), view.strides_bytes());
            assert_eq!(read.layout(), view.layout());
        }
        let expected_shape = view.shape();
        let expected_layout = view.layout();
        let reborrowed = view.reborrow();
        assert_eq!(reborrowed.shape(), expected_shape);
        assert_eq!(reborrowed.layout(), expected_layout);
    }
}
