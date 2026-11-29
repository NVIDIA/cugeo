// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod abi;
use abi::*;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

struct Plan(*mut c_void);
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe { cugeo_raster_plan_release(self.0) }
    }
}

unsafe fn report(error: *mut Error, code: u32, message: &[u8]) -> u32 {
    if let Some(error) = error.as_mut() {
        error.code = code;
        error.message.fill(0);
        for (out, byte) in error.message.iter_mut().zip(message.iter()).take(511) {
            *out = *byte as std::ffi::c_char;
        }
    }
    code
}

/// Copies host source into caller scratch, then samples scratch at source column + 1.
///
/// All records/storage must be addressable, host-resident, mutually disjoint and
/// retained until synchronous return. Images are nonempty matching UInt16 views;
/// strides/extents are validated by core. Scratch may change before a later
/// failure. Destination/status follow core warp semantics. No handle escapes.
///
/// # Safety
/// Pointers satisfy the installed example header's storage and lifetime contract.
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_example_copy_shift_host(
    source: *const Raster,
    scratch: *const Raster,
    destination: *const Raster,
    status: *mut u8,
    status_capacity: usize,
    error: *mut Error,
) -> u32 {
    let (Some(source), Some(scratch), Some(destination)) =
        (source.as_ref(), scratch.as_ref(), destination.as_ref())
    else {
        return report(error, 1, b"example raster record is null");
    };
    if [source.abi_size, scratch.abi_size, destination.abi_size]
        .iter()
        .any(|&size| size != size_of::<Raster>() as u32)
    {
        return report(error, 1, b"example raster ABI size is invalid");
    }
    let shape = (source.width, source.height, source.bands);
    if shape.0 == 0
        || shape.1 == 0
        || shape.2 == 0
        || shape != (scratch.width, scratch.height, scratch.bands)
        || shape != (destination.width, destination.height, destination.bands)
        || source.dtype != scratch.dtype
        || source.dtype != destination.dtype
    {
        return report(
            error,
            1,
            b"example requires nonempty matching image shapes and dtypes",
        );
    }
    let copy = LayoutCopyIo {
        abi_size: size_of::<LayoutCopyIo>() as u32,
        flags: 0,
        source_residency: 1,
        destination_residency: 1,
        source: *source,
        destination: *scratch,
        reserved: [0; 4],
    };
    let mut receipt: LayoutCopyReceipt = std::mem::zeroed();
    receipt.abi_size = size_of::<LayoutCopyReceipt>() as u32;
    let code = cugeo_raster_layout_copy_host_v1(&copy, &mut receipt, error);
    if code != 0 {
        return code;
    }
    if source.dtype != 2 {
        return report(error, 2, b"example supports UInt16 imagery");
    }
    let options = WarpOptions {
        abi_size: size_of::<WarpOptions>() as u32,
        source_width: source.width,
        source_height: source.height,
        destination_width: destination.width,
        destination_height: destination.height,
        bands: source.bands,
        dtype: source.dtype,
        interpolation: 1,
        destination_to_source: [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        has_source_nodata: 0,
        reserved: 0,
        source_nodata: 0.0,
        output_fill: 0.0,
        nodata_policy: 0,
        invalid_output_policy: 0,
    };
    let mut plan = Plan(ptr::null_mut());
    let code = cugeo_raster_plan_create(&options, &mut plan.0, error);
    if code != 0 {
        return code;
    }
    let io = WarpIo {
        abi_size: size_of::<WarpIo>() as u32,
        reserved: 0,
        source: *scratch,
        destination: *destination,
        source_validity: ptr::null(),
        source_validity_bytes: 0,
        destination_validity: ptr::null_mut(),
        destination_validity_bytes: 0,
        status,
        status_bytes: status_capacity,
        destination_x: 0,
        destination_y: 0,
    };
    cugeo_raster_warp_host(plan.0, &io, error)
}
