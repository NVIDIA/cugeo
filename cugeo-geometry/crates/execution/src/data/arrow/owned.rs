// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `release_*` helpers that invoke a producer's release callback on a live
//! Arrow base structure, containing any unwind.

use super::{ArrowArray, ArrowDeviceArray, ArrowSchema};
use crate::contain_panic;

fn release_owned_array(array: &mut ArrowArray) {
    if let Some(release) = array.release {
        let _ = contain_panic(|| {
            // SAFETY: The caller holds the one live base structure.
            unsafe { release(array) };
        });
    }
}

/// Release a live schema base. Calling this on released or untrusted input is
/// invalid for the same reasons as invoking a foreign function pointer directly.
///
/// # Safety
///
/// `schema` must be the one live base structure owned by the caller.
pub unsafe fn release_schema(schema: &mut ArrowSchema) {
    if let Some(release) = schema.release {
        let _ = contain_panic(|| {
            // SAFETY: Forwarded from this function's contract.
            unsafe { release(schema) };
        });
    }
}

/// Release a live array base.
///
/// # Safety
///
/// `array` must be the one live base structure owned by the caller.
pub unsafe fn release_array(array: &mut ArrowArray) {
    release_owned_array(array);
}

/// Release a live device-array base through its embedded array callback.
///
/// # Safety
///
/// `array` must be the one live device base structure owned by the caller.
pub unsafe fn release_device_array(array: &mut ArrowDeviceArray) {
    release_owned_array(&mut array.array);
}
