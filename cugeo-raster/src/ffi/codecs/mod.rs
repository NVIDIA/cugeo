// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Codec-specific C ABI leaves.
//!
//! The stable symbols remain part of the single `cugeo/raster/raster.h` ABI. This module
//! provides source ownership only; codec leaves do not select routing policy.

mod deflate_tiff;
mod device_read;
mod jpeg2000;
mod jpeg2000_affine;
pub(in crate::ffi) mod jpeg2000_batch;
mod jpeg2000_masks;
pub(in crate::ffi) mod jpeg2000_pool;
mod nvimagecodec;
mod nvtiff;
mod nvtiff_window;

#[cfg(test)]
pub(super) use nvimagecodec::*;
#[cfg(test)]
pub(super) use nvtiff::*;
