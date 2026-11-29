// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit host raster layout copying and conversion.
//!
//! The logical sample order is always `(row, column, band)`.  This operation
//! changes physical layout only: shape, dtype, and native sample bits are
//! preserved exactly.

use crate::memory::{Layout, LayoutClass, RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, Result};
use std::time::Instant;

mod prepared;
pub use prepared::{
    PreparedLayoutCopyHost, PreparedLayoutCopyMemoryInfo, PreparedLayoutCopyOptions,
    PreparedLayoutCopyPolicy, PreparedLayoutCopyReceipt, PreparedLayoutCopyRoute,
};

/// Backend that executed a layout copy.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutCopyBackend {
    Host = 1,
}

impl LayoutCopyBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
        }
    }
}

/// Concrete implementation selected after validating both raster views.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutCopyPath {
    Direct = 1,
    BipToBsq3 = 2,
    BipToBsq4 = 3,
    BipToBsq8 = 4,
    BipToBsqGeneric = 5,
    BsqToBip3 = 6,
    BsqToBip4 = 7,
    BsqToBip8 = 8,
    BsqToBipGeneric = 9,
    GenericStrided = 10,
}

impl LayoutCopyPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "host-direct-copy",
            Self::BipToBsq3 => "host-bip-to-bsq-c3",
            Self::BipToBsq4 => "host-bip-to-bsq-c4",
            Self::BipToBsq8 => "host-bip-to-bsq-c8",
            Self::BipToBsqGeneric => "host-bip-to-bsq-generic",
            Self::BsqToBip3 => "host-bsq-to-bip-c3",
            Self::BsqToBip4 => "host-bsq-to-bip-c4",
            Self::BsqToBip8 => "host-bsq-to-bip-c8",
            Self::BsqToBipGeneric => "host-bsq-to-bip-generic",
            Self::GenericStrided => "host-generic-strided",
        }
    }
}

/// Observable result of one synchronous host layout copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutCopyReceipt {
    source_layout: Layout,
    destination_layout: Layout,
    source_residency: Residency,
    destination_residency: Residency,
    backend: LayoutCopyBackend,
    path: LayoutCopyPath,
    logical_bytes: usize,
    output_bytes: usize,
    conversion_bytes: usize,
    copy_bytes: usize,
    allocation_count: usize,
    allocated_bytes: usize,
    execution_time_ns: u64,
}

impl LayoutCopyReceipt {
    pub const fn source_layout(self) -> Layout {
        self.source_layout
    }

    pub const fn destination_layout(self) -> Layout {
        self.destination_layout
    }

    pub const fn source_residency(self) -> Residency {
        self.source_residency
    }

    pub const fn destination_residency(self) -> Residency {
        self.destination_residency
    }

    pub const fn backend(self) -> LayoutCopyBackend {
        self.backend
    }

    pub const fn path(self) -> LayoutCopyPath {
        self.path
    }

    pub const fn logical_bytes(self) -> usize {
        self.logical_bytes
    }

    pub const fn output_bytes(self) -> usize {
        self.output_bytes
    }

    pub const fn conversion_bytes(self) -> usize {
        self.conversion_bytes
    }

    pub const fn copy_bytes(self) -> usize {
        self.copy_bytes
    }

    pub const fn allocation_count(self) -> usize {
        self.allocation_count
    }

    pub const fn allocated_bytes(self) -> usize {
        self.allocated_bytes
    }

    pub const fn execution_time_ns(self) -> u64 {
        self.execution_time_ns
    }

    /// Stable diagnostic representation for logs and benchmark artifacts.
    pub fn explain_json(self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"source_layout\":\"{}\",",
                "\"destination_layout\":\"{}\",\"source_residency\":\"{}\",",
                "\"destination_residency\":\"{}\",\"backend\":\"{}\",",
                "\"path\":\"{}\",\"logical_bytes\":{},\"output_bytes\":{},",
                "\"conversion_bytes\":{},\"copy_bytes\":{},",
                "\"allocation_count\":{},\"allocated_bytes\":{},",
                "\"host_to_device_transfer_bytes\":0,",
                "\"device_to_host_transfer_bytes\":0,",
                "\"device_to_device_copy_bytes\":0,\"execution_time_ns\":{}}}"
            ),
            self.source_layout,
            self.destination_layout,
            self.source_residency,
            self.destination_residency,
            self.backend.as_str(),
            self.path.as_str(),
            self.logical_bytes,
            self.output_bytes,
            self.conversion_bytes,
            self.copy_bytes,
            self.allocation_count,
            self.allocated_bytes,
            self.execution_time_ns,
        )
    }
}

fn checked_logical_bytes(source: &RasterView<'_>) -> Result<usize> {
    source
        .height()
        .checked_mul(source.width())
        .and_then(|value| value.checked_mul(source.bands()))
        .and_then(|value| value.checked_mul(source.dtype().size()))
        .ok_or_else(|| {
            Error::ResourceLimit("layout-copy logical byte count overflows size_t".into())
        })
}

fn layout_equivalent(source: &RasterView<'_>, destination: &RasterViewMut<'_>) -> bool {
    source.row_stride_bytes() == destination.row_stride_bytes()
        && source.pixel_stride_bytes() == destination.pixel_stride_bytes()
        && (source.bands() == 1 || source.band_stride_bytes() == destination.band_stride_bytes())
}

fn choose_path(source: &RasterView<'_>, destination: &RasterViewMut<'_>) -> LayoutCopyPath {
    if layout_equivalent(source, destination) {
        return LayoutCopyPath::Direct;
    }
    let bands = source.bands();
    match (source.layout_class(), destination.layout_class(), bands) {
        (Some(LayoutClass::Bip), Some(LayoutClass::Bsq), 3) => LayoutCopyPath::BipToBsq3,
        (Some(LayoutClass::Bip), Some(LayoutClass::Bsq), 4) => LayoutCopyPath::BipToBsq4,
        (Some(LayoutClass::Bip), Some(LayoutClass::Bsq), 8) => LayoutCopyPath::BipToBsq8,
        (Some(LayoutClass::Bip), Some(LayoutClass::Bsq), _) => LayoutCopyPath::BipToBsqGeneric,
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bip), 3) => LayoutCopyPath::BsqToBip3,
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bip), 4) => LayoutCopyPath::BsqToBip4,
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bip), 8) => LayoutCopyPath::BsqToBip8,
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bip), _) => LayoutCopyPath::BsqToBipGeneric,
        _ => LayoutCopyPath::GenericStrided,
    }
}

unsafe fn copy_one(
    source: *const u8,
    destination: *mut u8,
    source_offset: usize,
    destination_offset: usize,
    element_bytes: usize,
) {
    // SAFETY: complete layout/extent validation and caller non-overlap preconditions precede execution,
    // and every offset is formed from validated dimensions and strides.
    unsafe {
        std::ptr::copy_nonoverlapping(
            source.add(source_offset),
            destination.add(destination_offset),
            element_bytes,
        );
    }
}

unsafe fn copy_generic(source: &RasterView<'_>, destination: &mut RasterViewMut<'_>) {
    let source_pointer = source.as_ptr();
    let destination_pointer = destination.as_mut_ptr();
    let element = source.dtype().size();
    for row in 0..source.height() {
        for column in 0..source.width() {
            for band in 0..source.bands() {
                let source_offset = row * source.row_stride_bytes()
                    + column * source.pixel_stride_bytes()
                    + band * source.band_stride_bytes();
                let destination_offset = row * destination.row_stride_bytes()
                    + column * destination.pixel_stride_bytes()
                    + band * destination.band_stride_bytes();
                unsafe {
                    copy_one(
                        source_pointer,
                        destination_pointer,
                        source_offset,
                        destination_offset,
                        element,
                    );
                }
            }
        }
    }
}

unsafe fn copy_direct(source: &RasterView<'_>, destination: &mut RasterViewMut<'_>) {
    let source_pointer = source.as_ptr();
    let destination_pointer = destination.as_mut_ptr();
    let element = source.dtype().size();
    match source.layout() {
        Layout::TightlyPackedBip | Layout::PitchedBip => {
            let row_bytes = source.width() * source.bands() * element;
            for row in 0..source.height() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source_pointer.add(row * source.row_stride_bytes()),
                        destination_pointer.add(row * destination.row_stride_bytes()),
                        row_bytes,
                    );
                }
            }
        }
        Layout::TightlyPackedBil | Layout::PitchedBil => {
            let line_bytes = source.width() * element;
            for row in 0..source.height() {
                for band in 0..source.bands() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            source_pointer.add(
                                row * source.row_stride_bytes() + band * source.band_stride_bytes(),
                            ),
                            destination_pointer.add(
                                row * destination.row_stride_bytes()
                                    + band * destination.band_stride_bytes(),
                            ),
                            line_bytes,
                        );
                    }
                }
            }
        }
        Layout::TightlyPackedBsq | Layout::PitchedBsq => {
            let row_bytes = source.width() * element;
            for band in 0..source.bands() {
                for row in 0..source.height() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            source_pointer.add(
                                band * source.band_stride_bytes() + row * source.row_stride_bytes(),
                            ),
                            destination_pointer.add(
                                band * destination.band_stride_bytes()
                                    + row * destination.row_stride_bytes(),
                            ),
                            row_bytes,
                        );
                    }
                }
            }
        }
        Layout::SingleBandPacked => {
            let row_bytes = source.width() * element;
            for row in 0..source.height() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source_pointer.add(row * source.row_stride_bytes()),
                        destination_pointer.add(row * destination.row_stride_bytes()),
                        row_bytes,
                    );
                }
            }
        }
        Layout::GeneralStrided => unsafe { copy_generic(source, destination) },
    }
}

// At the widest specialized lane (C8 Float32), one block covers 8 KiB in
// each layout. Keeping both working regions small avoids revisiting a full
// image row for every band while leaving room for surrounding loop state in
// common L1 data caches.
const TRANSPOSE_BLOCK_PIXELS: usize = 256;

unsafe fn copy_interleave_generic(source: &RasterView<'_>, destination: &mut RasterViewMut<'_>) {
    let source_pointer = source.as_ptr();
    let destination_pointer = destination.as_mut_ptr();
    let element = source.dtype().size();
    for row in 0..source.height() {
        for column in 0..source.width() {
            let source_pixel =
                row * source.row_stride_bytes() + column * source.pixel_stride_bytes();
            let destination_pixel =
                row * destination.row_stride_bytes() + column * destination.pixel_stride_bytes();
            for band in 0..source.bands() {
                unsafe {
                    copy_one(
                        source_pointer,
                        destination_pointer,
                        source_pixel + band * source.band_stride_bytes(),
                        destination_pixel + band * destination.band_stride_bytes(),
                        element,
                    );
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn copy_blocked_band<T: Copy>(
    band: BlockedBandCopy,
    column_start: usize,
    column_end: usize,
) {
    let BlockedBandCopy {
        source_pointer,
        destination_pointer,
        source_row,
        destination_row,
        source_pixel_stride,
        destination_pixel_stride,
        source_band_offset,
        destination_band_offset,
    } = band;
    for column in column_start..column_end {
        let source_offset = source_row + column * source_pixel_stride + source_band_offset;
        let destination_offset =
            destination_row + column * destination_pixel_stride + destination_band_offset;
        // SAFETY: the caller has validated both complete extents and sample
        // alignment. Unaligned operations avoid forming typed references and
        // keep the raw-byte proof local; LLVM can still vectorize an eligible
        // packed-side unit-stride load or store.
        unsafe {
            destination_pointer
                .add(destination_offset)
                .cast::<T>()
                .write_unaligned(
                    source_pointer
                        .add(source_offset)
                        .cast::<T>()
                        .read_unaligned(),
                );
        }
    }
}

#[derive(Clone, Copy)]
struct BlockedBandCopy {
    source_pointer: *const u8,
    destination_pointer: *mut u8,
    source_row: usize,
    destination_row: usize,
    source_pixel_stride: usize,
    destination_pixel_stride: usize,
    source_band_offset: usize,
    destination_band_offset: usize,
}

unsafe fn copy_bip_bsq_blocked_typed<T: Copy>(
    source: &RasterView<'_>,
    destination: &mut RasterViewMut<'_>,
) {
    let source_pointer = source.as_ptr();
    let destination_pointer = destination.as_mut_ptr();
    for row in 0..source.height() {
        let source_row = row * source.row_stride_bytes();
        let destination_row = row * destination.row_stride_bytes();
        for column_start in (0..source.width()).step_by(TRANSPOSE_BLOCK_PIXELS) {
            let column_end = (column_start + TRANSPOSE_BLOCK_PIXELS).min(source.width());
            for band in 0..source.bands() {
                unsafe {
                    copy_blocked_band::<T>(
                        BlockedBandCopy {
                            source_pointer,
                            destination_pointer,
                            source_row,
                            destination_row,
                            source_pixel_stride: source.pixel_stride_bytes(),
                            destination_pixel_stride: destination.pixel_stride_bytes(),
                            source_band_offset: band * source.band_stride_bytes(),
                            destination_band_offset: band * destination.band_stride_bytes(),
                        },
                        column_start,
                        column_end,
                    );
                }
            }
        }
    }
}

unsafe fn copy_bip_bsq_blocked(source: &RasterView<'_>, destination: &mut RasterViewMut<'_>) {
    unsafe {
        match source.dtype() {
            DataType::U8 => copy_bip_bsq_blocked_typed::<u8>(source, destination),
            DataType::U16 => copy_bip_bsq_blocked_typed::<u16>(source, destination),
            DataType::F32 => copy_bip_bsq_blocked_typed::<f32>(source, destination),
        }
    }
}

macro_rules! specialized_bip_bsq_copy_typed {
    ($name:ident, $sample:ty, $bands:expr, [$($band:expr),+ $(,)?]) => {
        unsafe fn $name(source: &RasterView<'_>, destination: &mut RasterViewMut<'_>) {
            debug_assert_eq!(source.bands(), $bands);
            let source_pointer = source.as_ptr();
            let destination_pointer = destination.as_mut_ptr();
            for row in 0..source.height() {
                let source_row = row * source.row_stride_bytes();
                let destination_row = row * destination.row_stride_bytes();
                for column_start in (0..source.width()).step_by(TRANSPOSE_BLOCK_PIXELS) {
                    let column_end = (column_start + TRANSPOSE_BLOCK_PIXELS).min(source.width());
                    $(
                        unsafe {
                            copy_blocked_band::<$sample>(
                                BlockedBandCopy {
                                    source_pointer,
                                    destination_pointer,
                                    source_row,
                                    destination_row,
                                    source_pixel_stride: source.pixel_stride_bytes(),
                                    destination_pixel_stride: destination.pixel_stride_bytes(),
                                    source_band_offset: $band * source.band_stride_bytes(),
                                    destination_band_offset: $band * destination.band_stride_bytes(),
                                },
                                column_start,
                                column_end,
                            );
                        }
                    )+
                }
            }
        }
    };
}

macro_rules! specialized_bip_bsq_copy {
    ($name:ident, $bands:expr, [$($band:expr),+ $(,)?]) => {
        mod $name {
            use super::*;

            specialized_bip_bsq_copy_typed!(u8, u8, $bands, [$($band),+]);
            specialized_bip_bsq_copy_typed!(u16, u16, $bands, [$($band),+]);
            specialized_bip_bsq_copy_typed!(f32, f32, $bands, [$($band),+]);

            pub(super) unsafe fn run(
                source: &RasterView<'_>,
                destination: &mut RasterViewMut<'_>,
            ) {
                unsafe {
                    match source.dtype() {
                        DataType::U8 => u8(source, destination),
                        DataType::U16 => u16(source, destination),
                        DataType::F32 => f32(source, destination),
                    }
                }
            }
        }
    };
}

specialized_bip_bsq_copy!(copy_bip_bsq_3, 3, [0, 1, 2]);
specialized_bip_bsq_copy!(copy_bip_bsq_4, 4, [0, 1, 2, 3]);
specialized_bip_bsq_copy!(copy_bip_bsq_8, 8, [0, 1, 2, 3, 4, 5, 6, 7]);

/// Copies unchanged logical samples between caller-owned host layouts.
///
/// All validation is complete before the first destination byte is touched.
/// Both views must have identical shape and dtype, be host accessible, and
/// describe non-overlapping forward extents. No allocation or fallback occurs.
pub fn copy_layout_host(
    source: RasterView<'_>,
    mut destination: RasterViewMut<'_>,
) -> Result<LayoutCopyReceipt> {
    if !source.residency().is_host_accessible() || !destination.residency().is_host_accessible() {
        return Err(Error::Unsupported(
            "host layout copy requires host or pinned-host residency".into(),
        ));
    }
    if source.shape() != destination.shape() {
        return Err(Error::InvalidArgument(format!(
            "layout-copy shape mismatch: source {:?}, destination {:?}",
            source.shape(),
            destination.shape()
        )));
    }
    if source.dtype() != destination.dtype() {
        return Err(Error::InvalidArgument(format!(
            "layout-copy dtype mismatch: source {:?}, destination {:?}",
            source.dtype(),
            destination.dtype()
        )));
    }
    let logical_bytes = checked_logical_bytes(&source)?;
    let path = choose_path(&source, &destination);
    let started = Instant::now();
    unsafe {
        match path {
            LayoutCopyPath::Direct => copy_direct(&source, &mut destination),
            LayoutCopyPath::BipToBsq3 | LayoutCopyPath::BsqToBip3 => {
                copy_bip_bsq_3::run(&source, &mut destination)
            }
            LayoutCopyPath::BipToBsq4 | LayoutCopyPath::BsqToBip4 => {
                copy_bip_bsq_4::run(&source, &mut destination)
            }
            LayoutCopyPath::BipToBsq8 | LayoutCopyPath::BsqToBip8 => {
                copy_bip_bsq_8::run(&source, &mut destination)
            }
            LayoutCopyPath::BipToBsqGeneric | LayoutCopyPath::BsqToBipGeneric => {
                copy_bip_bsq_blocked(&source, &mut destination)
            }
            LayoutCopyPath::GenericStrided => copy_interleave_generic(&source, &mut destination),
        }
    }
    let execution_time_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok(LayoutCopyReceipt {
        source_layout: source.layout(),
        destination_layout: destination.layout(),
        source_residency: source.residency(),
        destination_residency: destination.residency(),
        backend: LayoutCopyBackend::Host,
        path,
        logical_bytes,
        output_bytes: logical_bytes,
        conversion_bytes: if path == LayoutCopyPath::Direct {
            0
        } else {
            logical_bytes
        },
        copy_bytes: logical_bytes,
        allocation_count: 0,
        allocated_bytes: 0,
        execution_time_ns,
    })
}
