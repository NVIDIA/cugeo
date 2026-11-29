// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Additive C ABI for bounded native resources and scheduler admission.

use super::{
    c_residency, call, close_owned_ffi_slot, ffi_control_alias, ffi_error_aliases,
    owner_slot_aliases_error, raster_residency, release_boxed, try_box, validate_v1_header,
    validate_zero_reserved, CError, CMemoryAdmission, CMemoryAdmissionInfoV1,
    CMemoryAdmissionOptionsV1, CMemoryAdmissionOwner, CMemoryCallbacksV1, CMemoryLease,
    CMemoryLeaseInfoV1, CMemoryResource, CMemoryResourceInfoV1, CMemoryResourceOptionsV1,
    CPreallocatedMemoryV1, CRmmResourceInfoV1, CRmmResourceOptionsV1, Code,
};
#[cfg(test)]
use super::{C_RESIDENCY_CUDA_DEVICE, ERROR_CAPACITY};
#[cfg(feature = "rmm")]
use crate::memory_resource::RmmResourceOptions;
use crate::memory_resource::{
    MemoryAdmission, MemoryAdmissionLease, MemoryAdmissionResult, MemoryCallbacks, MemoryResource,
    MemoryResourceInfo, MemoryResourceKind, MemoryResourceOptions, PreallocatedMemory,
};
use crate::{Error, Result};
use std::ptr;
#[cfg(test)]
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(test)]
use std::sync::Barrier;

const C_LEASE_EMPTY: u8 = 0;
const C_LEASE_WRITING: u8 = 1;
const C_LEASE_ACTIVE: u8 = 2;
const C_LEASE_READING: u8 = 3;
const C_LEASE_CLOSING: u8 = 4;

#[cfg(test)]
struct CLeaseCloseTestHook {
    target: usize,
    slot_published: Barrier,
    resume: Barrier,
}

#[cfg(test)]
static C_LEASE_CLOSE_TEST_HOOK: AtomicPtr<CLeaseCloseTestHook> = AtomicPtr::new(ptr::null_mut());

#[cfg(test)]
fn run_c_lease_close_test_hook(slot: *const CMemoryLease) {
    let hook = C_LEASE_CLOSE_TEST_HOOK.load(Ordering::Acquire);
    if hook.is_null() || unsafe { (*hook).target } != slot as usize {
        return;
    }
    unsafe { (*hook).slot_published.wait() };
    unsafe { (*hook).resume.wait() };
}

mod admission;
mod resource;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub(super) use admission::*;
#[allow(unused_imports)]
pub(super) use resource::*;
