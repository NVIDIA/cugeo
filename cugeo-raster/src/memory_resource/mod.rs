// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit, bounded memory resources and nonblocking scheduler admission.
//!
//! [`MemoryResource`] is a CUDA-context-bound owner used by
//! accelerated backends.  Its native implementation performs all callback
//! bookkeeping from bounded record tables and keeps stream-ordered frees
//! charged until their completion events become ready. Internal codec pools
//! may grow their tables under shared admission, including replacement overlap.
//! No process-global resource is installed.
//!
//! [`MemoryAdmission`] is the dependency-light scheduler gate.  It reserves
//! exact requested bytes without blocking and is intentionally separate from
//! a codec resource: a scheduler lease models simultaneously live work,
//! whereas allocations made inside one admitted operation remain charged to
//! that operation's device or pinned resource.  Keeping the ledgers separate
//! avoids charging one operation twice.

use crate::memory::Residency;
use crate::{Error, Result};
use std::ffi::c_void;

mod admission;
#[cfg(feature = "cuda")]
mod growing_pool;
#[cfg(feature = "nvjpeg2k")]
pub(crate) use admission::AdmissionAvailability;
#[cfg(feature = "cuda")]
pub(crate) use growing_pool::GrowingPool;
mod native_resource;
#[cfg(feature = "nvjpeg2k")]
pub(crate) use native_resource::NativeBudget;
mod resource;

pub use admission::{MemoryAdmission, MemoryAdmissionInfo, MemoryAdmissionLease};
#[cfg(feature = "cuda")]
pub(crate) use resource::native_check;
pub use resource::MemoryResource;

/// Native implementation selected for a bounded memory resource.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryResourceKind {
    /// A caller-owned allocation subdivided by cugeo-raster.
    Preallocated = 1,
    /// A private, hard-capped `cudaMallocAsync` pool.
    CudaAsyncPool = 2,
    /// Retained C/C++ stream-ordered allocation callbacks.
    Callback = 3,
}

/// Construction parameters for the separately gated RMM 26.8 adapter.
#[cfg(feature = "rmm")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmmResourceOptions {
    /// Initial bytes retained by the private physical pool.
    pub initial_pool_size_bytes: usize,
}

/// Build provenance and private-pool counters for an RMM-backed callback
/// resource. Logical requested-byte accounting remains in [`MemoryResourceInfo`].
#[cfg(feature = "rmm")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmmResourceInfo {
    pub version_major: u32,
    pub version_minor: u32,
    pub version_patch: u32,
    pub cccl_version: u32,
    pub git_commit: &'static str,
    pub license: &'static str,
    pub cuda_context: usize,
    pub device_ordinal: i32,
    /// Configured initial physical pool retention.
    pub initial_pool_size_bytes: u64,
    /// Configured finite physical retained-pool maximum.
    ///
    /// This is a backing-pool ceiling with bounded allocator slack, not the
    /// exact logical requested-byte cap reported by [`MemoryResourceInfo`].
    pub maximum_pool_size_bytes: u64,
    /// RMM's currently retained pool bytes, including free pool blocks.
    ///
    /// This is not an exact measurement of total allocator/device overhead.
    pub current_pool_size_bytes: u64,
    pub allocation_calls: u64,
    pub deallocation_calls: u64,
    pub allocation_failures: u64,
}

/// Result of a nonblocking memory-admission attempt.
#[derive(Debug)]
pub enum MemoryAdmissionResult {
    Acquired(MemoryAdmissionLease),
    WouldBlock,
}

/// Immutable context, device, residency, allocator and capacity configuration.
/// Allocation and free receive their operation stream independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryResourceOptions {
    kind: MemoryResourceKind,
    residency: Residency,
    cuda_context: usize,
    device_ordinal: i32,
    guaranteed_alignment: usize,
    hard_capacity_bytes: usize,
    record_capacity: usize,
}

impl MemoryResourceOptions {
    /// Constructs a resource configuration around a borrowed CUDA context.
    ///
    /// # Safety
    ///
    /// The context must belong to the declared device and remain alive until
    /// every resource, retained consumer, allocation and pending free is
    /// released. It must be current during explicit resource operations.
    pub unsafe fn new(
        kind: MemoryResourceKind,
        residency: Residency,
        cuda_context: usize,
        device_ordinal: i32,
        guaranteed_alignment: usize,
        hard_capacity_bytes: usize,
        record_capacity: usize,
    ) -> Result<Self> {
        let value = Self {
            kind,
            residency,
            cuda_context,
            device_ordinal,
            guaranteed_alignment,
            hard_capacity_bytes,
            record_capacity,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(self) -> Result<()> {
        if !matches!(
            self.residency,
            Residency::PinnedHost | Residency::CudaDevice
        ) {
            return Err(Error::InvalidArgument(
                "a stream-ordered memory resource must be pinned-host or cuda-device".into(),
            ));
        }
        if self.cuda_context == 0 {
            return Err(Error::InvalidArgument(
                "memory resource CUDA context is null".into(),
            ));
        }
        if self.device_ordinal < 0 {
            return Err(Error::InvalidArgument(
                "memory resource device ordinal is negative".into(),
            ));
        }
        if self.guaranteed_alignment == 0 || !self.guaranteed_alignment.is_power_of_two() {
            return Err(Error::InvalidArgument(
                "memory resource guaranteed alignment must be a nonzero power of two".into(),
            ));
        }
        if self.hard_capacity_bytes == 0 {
            return Err(Error::InvalidArgument(
                "memory resource hard capacity must be nonzero".into(),
            ));
        }
        if self.record_capacity == 0 {
            return Err(Error::InvalidArgument(
                "memory resource record capacity must be nonzero".into(),
            ));
        }
        Ok(())
    }

    pub const fn kind(self) -> MemoryResourceKind {
        self.kind
    }
    pub const fn residency(self) -> Residency {
        self.residency
    }
    pub const fn cuda_context(self) -> usize {
        self.cuda_context
    }
    pub const fn device_ordinal(self) -> i32 {
        self.device_ordinal
    }
    pub const fn guaranteed_alignment(self) -> usize {
        self.guaranteed_alignment
    }
    pub const fn hard_capacity_bytes(self) -> usize {
        self.hard_capacity_bytes
    }
    pub const fn record_capacity(self) -> usize {
        self.record_capacity
    }
}

/// Retained C/C++ callback owner.  Callbacks are invoked only by native code
/// with the configured CUDA context current and the actual operation stream passed
/// explicitly.  They must be thread-safe and must never throw or unwind.
/// Return the public raster error code; resource exhaustion is code 8.
#[derive(Clone, Copy)]
pub struct MemoryCallbacks {
    pub owner: *mut c_void,
    pub retain: unsafe extern "C" fn(*mut c_void),
    pub release: unsafe extern "C" fn(*mut c_void),
    pub allocate: unsafe extern "C" fn(
        *mut c_void,
        usize,
        i32,
        u32,
        usize,
        usize,
        usize,
        *mut *mut c_void,
    ) -> u32,
    pub free:
        unsafe extern "C" fn(*mut c_void, usize, i32, u32, *mut c_void, usize, usize, usize) -> u32,
}

/// Caller-owned CUDA allocation subdivided without fallback.
#[derive(Clone, Copy)]
pub struct PreallocatedMemory {
    pub data: *mut c_void,
    pub extent_bytes: usize,
    pub allocation_alignment: usize,
    pub owner: *mut c_void,
    pub retain: unsafe extern "C" fn(*mut c_void),
    pub release: unsafe extern "C" fn(*mut c_void),
}

/// Exact requested-byte counters for a native resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryResourceInfo {
    pub kind: MemoryResourceKind,
    pub residency: Residency,
    pub cuda_context: usize,
    pub device_ordinal: i32,
    pub creator_pid: u64,
    pub guaranteed_alignment_bytes: u64,
    pub hard_capacity_bytes: u64,
    pub record_capacity: u64,
    pub allocation_requests: u64,
    pub successful_allocations: u64,
    pub allocation_failures: u64,
    /// Sum of native requests in the owning process/context, including rejected
    /// attempts. Overflow is converted into a tracker failure and rejection.
    pub requested_bytes: u64,
    /// Active allocations plus pending or completion-event-quarantined frees.
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub largest_request_bytes: u64,
    pub free_requests: u64,
    /// Free operations successfully ordered on their supplied streams.
    pub successful_frees: u64,
    pub free_failures: u64,
    /// Bytes whose stream-ordered frees have completed and were reconciled.
    pub freed_bytes: u64,
    pub capacity_failures: u64,
    pub tracker_failures: u64,
    pub invalid_free_count: u64,
    pub pending_free_count: u64,
    pub live_allocation_count: u64,
    pub closed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::{ByteBoundedSchedule, ByteBoundedScheduler, LiveAllocation, TileShape};
    #[cfg(feature = "cuda")]
    use std::ffi::{c_int, c_uint, c_void};
    #[cfg(feature = "cuda")]
    use std::ptr;
    #[cfg(feature = "cuda")]
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    include!("memory_resource_tests.rs");
    include!("memory_resource_device_tests.rs");
}
