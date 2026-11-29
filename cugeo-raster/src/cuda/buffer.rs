// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{CudaEvent, StreamBinding};
use crate::{CudaBipAllocation, CudaBipAllocationPlan, DataType, Error, MemoryAdmission, Result};
use std::ffi::c_void;

pub(crate) fn allocate(
    context: usize,
    bytes: usize,
    admission: &MemoryAdmission,
) -> Result<CudaBipAllocation> {
    let capacity = capacity(bytes)?;
    CudaBipAllocationPlan::new(context, bytes, 1, 1, DataType::U8, 8, capacity)?
        .allocate_admitted(admission)
}

pub(crate) fn capacity(bytes: usize) -> Result<usize> {
    bytes
        .checked_add(7)
        .map(|n| n & !7)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("CUDA prepared buffer extent overflow".into()))
}

/// Synchronous preparation upload. The caller's host bytes may be released on
/// return, including after a failed copy. Only the supplied stream is drained.
pub(crate) unsafe fn upload(
    source: *const c_void,
    bytes: usize,
    binding: &StreamBinding,
    admission: &MemoryAdmission,
) -> Result<CudaBipAllocation> {
    let allocation = allocate(binding.context, bytes, admission)?;
    let mut completion = CudaEvent::create(binding.context, "prepare upload completion")?;
    let submission = binding.submission()?;
    let copy = super::cuda_copy_async(
        allocation.as_ptr() as *mut c_void,
        source,
        bytes,
        1,
        binding.raw(),
        "upload prepared immutable buffer",
    );
    if let Err(error) = copy {
        if unsafe { super::synchronize(binding.raw() as *mut c_void) } != 0 {
            std::process::abort();
        }
        return Err(error);
    }
    if let Err(error) = completion.record(binding.raw(), "record preparation upload") {
        if unsafe { super::synchronize(binding.raw() as *mut c_void) } != 0 {
            std::process::abort();
        }
        return Err(error);
    }
    completion.wait("complete preparation upload")?;
    submission.finish()?;
    Ok(allocation)
}
